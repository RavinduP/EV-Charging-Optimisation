"""Seal the Phase 11B choices before reading exploratory historical outcomes."""

from dataclasses import asdict
import json

import numpy as np
import pandas as pd

from src.final_evaluation import digest, write_json
from src.ml_experiments.candidate_models import ALIASES, CONTROLS, Candidate
from src.ml_experiments.experiment_data import PHASE_A
from src.ml_experiments.experiment_integrity import hash_file
from src.ml_experiments.refit_data import rows_fingerprint
from src.ml_data import TASKS


MODEL_VERSION = "phase11c-v1"
EXPECTED_SELECTED = dict(zip(ALIASES, ("A1-09", "A2-11", "B-07", "C-07"), strict=True))
EXPECTED_REFERENCES = dict(zip(ALIASES, ("A1-02", "A2-09", "B-01", "C-01"), strict=True))
ROLES = {"selected": "best_overall", "refitted_control": "best_control", "statistical_reference": "best_reference"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_protocol(original, data, config):
    boundaries = original["boundaries"]
    expected = dict(train_start="2021-10-01", calibration_start="2022-07-01", test_start="2022-08-01",
                    test_stop="2022-09-30", test_label_cutoff="2022-10-01")
    if (any(boundaries.get(key) != value for key, value in expected.items())
            or config["interval_minutes"] != 15 or data["forecast"]["interval_minutes"] != 15
            or config["future_horizon_minutes"] != 120):
        raise ValueError("Phase 11C requires the original boundaries, 15-minute grid and 120-minute horizon.")


def _candidate(entry):
    values = {field: entry[field] for field in Candidate.__dataclass_fields__}
    values["features"] = tuple(values["features"])
    return Candidate(**values)


def make_selection(root, development, original, data, config, station):
    """Cross-check the saved choices against their fixed, four-fold comparison."""
    directory = root / PHASE_A / "phase11b"
    provisional = read_json(directory / "provisional_selected_models.json")
    plan = read_json(directory / "run_plan.json")
    manifest = pd.read_csv(directory / "candidate_manifest.csv", keep_default_na=False).set_index("candidate_id")
    rankings = pd.read_csv(directory / "model_rankings.csv").set_index("candidate_id")
    metrics = pd.read_csv(directory / "validation_fold_metrics.csv")
    expected_ids = {"selected": EXPECTED_SELECTED, "refitted_control": CONTROLS,
                    "statistical_reference": EXPECTED_REFERENCES}
    planned = {row["candidate_id"]: _candidate(row) for row in plan["candidates"]}
    choices, schemas = {}, {}
    for task in ALIASES:
        choices[task], schemas[task] = {}, {}
        population = development.rows[task]
        target = TASKS[task][1]
        for role, key in ROLES.items():
            saved = provisional["tasks"][task][key]
            candidate = _candidate(saved)
            identity = candidate.candidate_id
            if (identity != expected_ids[role][task] or candidate != planned[identity] or candidate.task != task
                    or candidate.primary_metric != config["primary_metric"][task]
                    or candidate.secondary_metric != config["secondary_tie_breaker"][task]):
                raise ValueError(f"Saved {task} {role} differs from the fixed Phase 11B choice.")
            catalog = manifest.loc[identity]
            if (catalog.algorithm != candidate.algorithm or catalog.features != "; ".join(candidate.features)
                    or json.loads(catalog.parameters) != candidate.parameters
                    or catalog.target_treatment != candidate.target_treatment):
                raise ValueError(f"Candidate manifest disagrees for {identity}.")
            rank = rankings.loc[identity]
            matched = metrics.loc[metrics.candidate_id.eq(identity) & metrics.status.eq("success")]
            expected_folds = set(config["validation_month_edges"][:-1])
            if (len(matched) != candidate.fold_budget or set(matched.fold + "-01") != expected_folds
                    or not rank[key] or not np.isclose(matched[candidate.primary_metric].mean(),
                                                       saved["validation_primary"], rtol=1e-12, atol=1e-12)):
                raise ValueError(f"Validation evidence is incomplete or inconsistent for {identity}.")
            if not set(candidate.features).issubset(population) or target in candidate.features:
                raise ValueError(f"Unsupported development predictor in {identity}.")
            evidence = {field: float(rank[field]) for field in ("mean_mae", "mean_rmse", "mean_r2", "mean_bias",
                                                                "sd_mae", "sd_rmse", "improvement_vs_control_pct")}
            evidence.update(folds=len(matched), primary_metric=candidate.primary_metric, folds_won=int(rank.folds_win),
                            primary_mean=float(saved["validation_primary"]))
            rationale = saved["justification"]
            if role == "selected" and task == "duration":
                rationale += " The predeclared MAE winner is retained despite worse validation RMSE, signed bias magnitude and R²."
            definition = asdict(candidate)
            # Serialised tuples are JSON arrays. Use the same representation before sealing.
            definition["features"] = list(candidate.features)
            definition.update(validation=evidence, selection_rationale=rationale)
            choices[task][role], schemas[task][role] = definition, candidate
    row_ids = {task: rows_fingerprint(frame) for task, frame in development.rows.items()}
    input_hashes = {name: hash_file(directory / name) for name in (
        "provisional_selected_models.json", "candidate_manifest.csv", "run_plan.json", "model_rankings.csv",
        "validation_fold_metrics.csv",
    )}
    body = dict(model_version=MODEL_VERSION, phase11b_fingerprint=plan["fingerprint"],
                phase11b_inputs=input_hashes, selection_basis="Phase 11B complete matched development folds",
                config_fingerprint=digest({"experiment": config, "original": original, "data": data, "station": station}),
                dataset_fingerprint=digest({"rows": row_ids, "pre_origin_demand_grid": rows_fingerprint(development.grid)}),
                population_fingerprints=row_ids, training_populations=development.counts,
                cutoff_exclusive=original["boundaries"]["calibration_start"], bounds=original["boundaries"],
                station_context=station, tasks=choices)
    body["selection_fingerprint"] = digest(body)
    return body, schemas


def freeze_selection(path, manifest):
    """Create an immutable logical selection record for this experiment version."""
    if path.is_file():
        if read_json(path) != manifest:
            raise ValueError("The existing sealed selection differs. Historical outcomes cannot revise this experiment.")
    else:
        write_json(path, manifest)
    return hash_file(path)


def verify_selection(path, expected_hash):
    if hash_file(path) != expected_hash:
        raise ValueError("The sealed model selection changed after it was written.")
    saved = read_json(path)
    if saved["model_version"] != MODEL_VERSION or saved["selection_fingerprint"] != digest(
        {field: value for field, value in saved.items() if field != "selection_fingerprint"}
    ):
        raise ValueError("The selection manifest is invalid.")
    return saved
