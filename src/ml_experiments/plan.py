"""Record bounded candidate priorities and the predeclared comparison rules."""

import pandas as pd


def candidate_plan(config):
    records = []

    def add(task, phase, metric, candidate, priority, reason, dependency="existing"):
        records.append(dict(task=task, phase=phase, primary_metric=metric, candidate=candidate,
                            priority=priority, dependency=dependency, rationale=reason))

    for task in ("demand_lag", "demand_calendar"):
        metric = config["primary_metric"][task]
        for candidate, reason in (
            ("Training mean", "Volume reference with stable unseen-calendar fallback."),
            ("Weekday-slot mean", "Strong original RMSE reference and operationally calendar-only."),
            ("Existing Random Forest", "Refit at each origin with original settings for a fair feature-only control."),
            ("Poisson regression", "Small nonnegative conditional-mean count model with regularisation and calendar terms."),
            ("Extra Trees", "Fast randomised splits for weather-free nonlinear effects and lag interactions."),
        ):
            add(task, "11B", metric, candidate, "first", reason)
        if task == "demand_lag":
            add(task, "11B", metric, "Previous-week naive", "first", "Only use the historical corresponding slot when already observed.")
        else:
            add(task, "11B", metric, "Hourly forecast then disaggregate", "first",
                "Broader target bins may reduce sparsity. Learn profiles on train; score on the same 15-minute targets.")
    for task in ("energy", "duration"):
        metric = config["primary_metric"][task]
        for candidate, reason in (
            ("Training median", "Strong robust absolute-error baseline for right-skewed outcomes."),
            ("Existing absolute-loss Gradient Boosting", "Refit at each origin with the original configuration before changing features."),
            ("Extra Trees", "Small-tabular nonlinear reference with fold-local handling of categories."),
            ("Robust or log1p regression", "Compare an absolute/Huber loss and log compression. Invert before judging original units."),
        ):
            add(task, "11B", metric, candidate, "first", reason)
    for task, metric in config["primary_metric"].items():
        for candidate, reason in (
            ("CatBoost", "Consider native categoricals at small sample sizes. Any internal target statistics must respect time order and fold isolation."),
            ("XGBoost", "Regularised shallow boosting with a count or robust objective appropriate to the target."),
            ("LightGBM", "Efficient histogram boosting. Limit leaves and require sufficient rows per leaf on this small cohort."),
        ):
            add(task, "11B", metric, candidate, "optional", reason, "optional later, one external family")
    for candidate, reason in (
        ("Empirical residual calibration", "Original comparator preserving day blocks and paired session residuals."),
        ("Quantile Gradient Boosting", "Direct conditional lower/upper quantiles for asymmetric residuals."),
        ("Quantile boosted trees", "Conditional interval estimates if sample support warrants the extra dependency."),
        ("Calibrated prediction intervals", "Use held-out July calibration after point selection, diagnose coverage, width and reliability separately."),
    ):
        add("uncertainty", "later", "coverage and width", candidate, "deferred", reason,
            "optional later" if candidate == "Quantile boosted trees" else "existing")
    return pd.DataFrame(records)
