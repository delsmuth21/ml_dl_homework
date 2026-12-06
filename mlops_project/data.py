"""Read the course CSV directly from S3 and create a reproducible holdout."""

import boto3
from botocore.config import Config
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import Settings


def read_s3_csv(settings: Settings, client=None) -> pd.DataFrame:
    """The injected client is useful for offline checks; production uses boto3."""
    if client is None:
        client = boto3.client(
            "s3", endpoint_url=settings.endpoint_url, region_name=settings.region,
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"},
                          connect_timeout=15, read_timeout=120,
                          retries={"max_attempts": 3, "mode": "standard"}),
        )
    response = client.get_object(Bucket=settings.bucket, Key=settings.key)
    stream = response["Body"]
    try:
        frame = pd.read_csv(stream)
    finally:
        stream.close()
    if frame.empty:
        raise ValueError("The S3 CSV is empty.")
    frame.attrs["source"] = {
        "bucket": settings.bucket,
        "key": settings.key,
        "etag": response.get("ETag"),
        "version_id": response.get("VersionId"),
    }
    return frame


def prepare_data(frame: pd.DataFrame, settings: Settings):
    """No learned preprocessing is performed here. The target must be numeric."""
    settings.validate_training()
    columns = [*settings.feature_columns, settings.target_column, settings.group_column]
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Columns absent from the CSV: {missing}")
    # Keep different snapshots of one listing, but remove exact source-row copies.
    # Splitting by listing_id below keeps all snapshots of an object together.
    data = frame.drop_duplicates().copy()
    target = pd.to_numeric(data[settings.target_column], errors="coerce")
    valid = target.notna() & np.isfinite(target) & (target > 0)
    if data[settings.group_column].isna().any():
        raise ValueError("Listing identifiers must not be missing.")
    X = data.loc[valid, list(settings.feature_columns)].reset_index(drop=True)
    y = target.loc[valid].astype(float).reset_index(drop=True)
    groups = data.loc[valid, settings.group_column].astype(str).reset_index(drop=True)
    if len(y) < 10 or y.nunique() < 2:
        raise ValueError("Need at least 10 valid rows and a non-constant numeric target.")
    report = {
        "input_rows": len(frame),
        "duplicate_rows_removed": len(frame) - len(data),
        "invalid_targets_removed": int((~valid).sum()),
        "usable_rows": len(X),
        "feature_columns": list(settings.feature_columns),
        "target_column": settings.target_column,
        "group_column": settings.group_column,
        "unique_listings": int(groups.nunique()),
    }
    return X, y, groups, report


def split_data(X, y, groups, settings: Settings):
    if len(X) != len(y) or len(X) != len(groups):
        raise ValueError("X, y and groups must have the same number of rows.")
    if groups.nunique() < 2:
        raise ValueError("Need at least two distinct listing identifiers.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=settings.test_size,
                                 random_state=settings.random_state)
    train_index, test_index = next(splitter.split(X, y, groups))
    if set(groups.iloc[train_index]) & set(groups.iloc[test_index]):
        raise AssertionError("Listing leakage between train and test.")
    result = X.iloc[train_index], X.iloc[test_index], y.iloc[train_index], y.iloc[test_index]
    if len(result[0]) < 2 or len(result[1]) < 2:
        raise ValueError("Both train and test must contain at least two rows.")
    return result
