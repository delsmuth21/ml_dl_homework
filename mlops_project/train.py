"""Batch entry point: python -m mlops_project.train."""

from datetime import datetime, timezone
import json
import platform

from dotenv import load_dotenv
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
import sklearn

from .config import Settings
from .data import prepare_data, read_s3_csv, split_data
from .modeling import load_pipeline, make_pipeline, regression_metrics, save_pipeline, write_json


def train(settings: Settings, client=None):
    settings.validate_training()
    raw = read_s3_csv(settings, client=client)
    X, y, groups, data_report = prepare_data(raw, settings)
    X_train, X_test, y_train, y_test = split_data(X, y, groups, settings)
    pipeline = make_pipeline(settings)
    pipeline.fit(X_train, y_train)
    prediction = pipeline.predict(X_test)
    baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": raw.attrs.get("source", {}),
        "data": data_report,
        "train_rows": len(X_train), "test_rows": len(X_test),
        "random_state": settings.random_state,
        "test_size": settings.test_size,
        "split": {
            "method": "GroupShuffleSplit",
            "group_column": settings.group_column,
            "train_listings": int(groups.loc[X_train.index].nunique()),
            "test_listings": int(groups.loc[X_test.index].nunique()),
            "overlapping_listings": len(set(groups.loc[X_train.index]) & set(groups.loc[X_test.index])),
        },
        "model_parameters": {
            "n_estimators": settings.n_estimators,
            "max_depth": settings.max_depth,
            "min_samples_leaf": settings.min_samples_leaf,
        },
        "model": regression_metrics(y_test, prediction),
        "baseline": regression_metrics(y_test, baseline.predict(X_test)),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    model_path = settings.model_dir / "model.pkl"
    save_pipeline(pipeline, model_path)
    reloaded = load_pipeline(model_path)
    np.testing.assert_allclose(prediction, reloaded.predict(X_test), rtol=1e-12, atol=1e-12)
    write_json(settings.model_dir / "metrics.json", report)
    # The request example comes from the actual holdout, never a guessed schema.
    example = json.loads(X_test.head(2).to_json(orient="records"))
    write_json(settings.model_dir / "example_request.json", {"records": example})
    pd.DataFrame({"y_true": y_test.to_numpy(), "prediction": prediction}).to_csv(
        settings.model_dir / "test_predictions.csv", index=False,
    )
    return report


def main():
    load_dotenv()
    report = train(Settings.from_env())
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
