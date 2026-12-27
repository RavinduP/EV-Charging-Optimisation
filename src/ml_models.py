"""Create comparable training-only statistical and tree-based estimators."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class ReferenceRegressor(RegressorMixin, BaseEstimator):
    """A persisted constant, calendar lookup or previous-week reference."""

    def __init__(self, method):
        self.method = method

    def fit(self, X, y):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        self.value_ = 0.0 if self.method == "zero" else float(
            np.median(y) if self.method == "training_median" else np.mean(y)
        )
        if self.method == "weekday_slot_mean":
            keys = ["day_of_week", "hour", "minute"]
            self.weekday_slot_means_ = X[keys].assign(observed=np.asarray(y)).groupby(keys)["observed"].mean()
        return self

    def predict(self, X):
        if self.method == "weekday_slot_mean":
            lookup = pd.MultiIndex.from_frame(X[["day_of_week", "hour", "minute"]])
            return self.weekday_slot_means_.reindex(lookup).fillna(self.value_).to_numpy()
        if self.method == "previous_week":
            return X["count_lag_672"].to_numpy(dtype=float)
        return np.full(len(X), self.value_)


def reference_names(task: str) -> tuple[str, ...]:
    if task == "demand_lag":
        return "zero", "training_mean", "weekday_slot_mean", "previous_week"
    if task == "demand_calendar":
        return "zero", "training_mean", "weekday_slot_mean"
    return ("training_median",)


def make_pipeline(family: str, parameters: dict, categories: tuple[str, ...], seed: int) -> Pipeline:
    if family == "reference":
        return Pipeline([("regressor", ReferenceRegressor(**parameters))])
    if family == "random_forest":
        regressor = RandomForestRegressor(**parameters, random_state=seed, n_jobs=1)
    elif family == "hist_poisson":
        regressor = HistGradientBoostingRegressor(**parameters, loss="poisson", early_stopping=False, random_state=seed)
    elif family == "gradient_boosting":
        regressor = GradientBoostingRegressor(**parameters, random_state=seed)
    else:
        raise ValueError(f"Unsupported model family: {family}.")
    steps = []
    if categories:
        encoder = ColumnTransformer(
            [("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(categories))],
            remainder="passthrough",
        )
        steps.append(("encoding", encoder))
    return Pipeline([*steps, ("regressor", regressor)])


def validated_features(frame: pd.DataFrame, features, categories=()) -> pd.DataFrame:
    """Require the exact predictor schema and return its recorded feature order."""
    if not frame.columns.is_unique or set(frame.columns) != set(features):
        raise ValueError("Prediction inputs must contain exactly the saved feature columns.")
    ordered = frame.loc[:, list(features)].copy()
    if ordered.empty or ordered.isna().any().any():
        raise ValueError("Prediction inputs must be nonempty and complete.")
    for column in features:
        if column in categories:
            ordered[column] = ordered[column].astype("string")
        else:
            ordered[column] = pd.to_numeric(ordered[column], errors="raise").astype(float)
            if not np.isfinite(ordered[column]).all():
                raise ValueError(f"Predictor {column} must be finite.")
    return ordered


def nonnegative_predict(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    if tuple(pipeline.feature_names_in_) != tuple(X.columns):
        raise ValueError("Prediction feature order disagrees with the fitted pipeline.")
    predictions = np.asarray(pipeline.predict(X), dtype=float)
    if predictions.shape != (len(X),) or not np.isfinite(predictions).all():
        raise ValueError("Model predictions must be finite scalar values for every row.")
    return np.maximum(predictions, 0.0)
