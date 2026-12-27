"""Fingerprint original and earlier-phase artifacts independently of Git state."""

from hashlib import file_digest, sha256


PROTECTED = ("data/raw", "data/processed", "models", "dashboard", "src", "reports", "config",
             "outputs/results", "outputs/figures")
STAGE_DIRECTORIES = {"phase11b", "phase11b_smoke", "dashboard_development", "__pycache__"}
PHASE_B_FILES = {
    "candidate_models.py", "experiment_training.py", "experiment_data.py", "experiment_evaluation.py",
    "experiment_reporting.py", "experiment_integrity.py", "ml_improvement_evaluation.md",
}
PHASE_C_MODULES = {
    "prediction_adapter.py", "refit_data.py", "refit_selection.py", "refit_training.py",
    "historical_evaluation.py", "refit_reporting.py",
}
PHASE_12_MODULES = {"forecast_provider.py", "july_calibration.py", "forecast_comparison.py", "uncertainty_reporting.py"}
PHASE_12B_MODULES = {"ga_integration.py", "integration_reporting.py", "pilot_evidence.py"}


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _protected(path, include_phase11b, include_phase11c):
    parts = path.parts
    if (parts[:3] == ("models", "experiments", "uncertainty")
            or {"phase12a", "phase12b"}.intersection(parts)
            or (parts[:2] == ("src", "ml_experiments") and path.name in PHASE_12_MODULES | PHASE_12B_MODULES)
            or path.as_posix() in ("config/ml_uncertainty_experiment_config.json", "reports/ml_uncertainty_comparison.md",
                                   "config/ml_ga_experiment_config.json", "reports/ml_ga_integration_report.md")):
        return False
    if include_phase11c:
        return path.suffix not in (".lock", ".pyc") and not {"dashboard_development", "__pycache__"}.intersection(parts)
    excluded_dirs = {"phase11c", "dashboard_development", "__pycache__"} if include_phase11b else STAGE_DIRECTORIES | {"phase11c"}
    if path.suffix in (".lock", ".pyc") or excluded_dirs.intersection(parts):
        return False
    if parts[:2] == ("models", "experiments"):
        return False
    if (parts[:2] == ("src", "ml_experiments") and path.name in PHASE_C_MODULES
            or path.as_posix() == "reports/ml_final_model_evaluation.md"):
        return False
    # Phase 11B omitted this helper from its fingerprint, so its old checkpoints remain reproducible.
    return include_phase11b or path.name not in PHASE_B_FILES


def protected_snapshot(root, *, include_phase11b=False, include_phase11c=False):
    """Hash artifact stages strictly preceding the requested comparison."""
    paths = sorted(path.relative_to(root) for group in PROTECTED for path in (root / group).rglob("*")
                   if path.is_file() and _protected(path.relative_to(root), include_phase11b, include_phase11c))
    combined = sha256()
    for relative in paths:
        combined.update(relative.as_posix().encode())
        combined.update(bytes.fromhex(hash_file(root / relative)))
    return {"file_count": len(paths), "sha256": combined.hexdigest()}


def verify_snapshot(before, after):
    if before != after:
        raise RuntimeError("A protected input or earlier-phase artifact changed during the comparison.")
