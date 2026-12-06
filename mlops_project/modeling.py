"""All fitted feature transformations are stored inside the sklearn Pipeline."""

import json
import os
from pathlib import Path
import pickle
import tempfile

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted

from .config import Settings


class FrameSchema(TransformerMixin, BaseEstimator):
    """Remember training columns and normalise missing values and scalar types."""

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame) or X.empty:
            raise ValueError("Expected a non-empty pandas DataFrame.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.numeric_columns_ = [
            c for c in X if pd.api.types.is_numeric_dtype(X[c])
            and not pd.api.types.is_bool_dtype(X[c])
        ]
        self.categorical_columns_ = [c for c in X if c not in self.numeric_columns_]
        return self

    def transform(self, X):
        check_is_fitted(self)
        if not isinstance(X, pd.DataFrame):
            raise ValueError("Expected a pandas DataFrame with named columns.")
        missing = sorted(set(self.feature_names_in_) - set(X.columns))
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        result = X.loc[:, list(self.feature_names_in_)].copy()
        for column in self.numeric_columns_:
            try:
                result[column] = pd.to_numeric(result[column], errors="raise").astype(float)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Feature {column!r} must contain numbers or null.") from error
            if np.isinf(result[column]).any():
                raise ValueError(f"Feature {column!r} contains infinity.")
        for column in self.categorical_columns_:
            result[column] = result[column].map(
                lambda value: np.nan if pd.isna(value) else str(value)
            ).astype(object)
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return self.feature_names_in_


def make_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__",
                                   keep_empty_features=True)),
        ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=2,
                                  max_categories=64, sparse_output=True)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=np.number)),
        ("categorical", categorical, make_column_selector(dtype_exclude=np.number)),
    ], remainder="drop")


def make_estimator(settings: Settings):
    return RandomForestRegressor(
        n_estimators=settings.n_estimators, max_depth=settings.max_depth,
        min_samples_leaf=settings.min_samples_leaf, n_jobs=-1,
        random_state=settings.random_state,
    )


def make_pipeline(settings: Settings):
    return Pipeline([
        ("schema", FrameSchema()),
        ("preprocessor", make_preprocessor()),
        ("model", make_estimator(settings)),
    ])


def regression_metrics(y_true, prediction):
    return {
        "mae": float(mean_absolute_error(y_true, prediction)),
        "rmse": float(root_mean_squared_error(y_true, prediction)),
        "r2": float(r2_score(y_true, prediction)),
    }


def save_pipeline(pipeline: Pipeline, path: str | Path):
    """Atomic replacement prevents the API from reading a partially written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            pickle.dump(pipeline, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_pipeline(path: str | Path) -> Pipeline:
    # Only load the artifact produced by this project's training step.
    with Path(path).open("rb") as stream:
        pipeline = pickle.load(stream)
    if not isinstance(pipeline, Pipeline) or "schema" not in pipeline.named_steps:
        raise ValueError("model.pkl must contain this project's sklearn Pipeline.")
    check_is_fitted(pipeline.named_steps["schema"])
    check_is_fitted(pipeline.named_steps["model"])
    return pipeline


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
