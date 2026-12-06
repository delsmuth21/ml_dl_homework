"""Configuration contains no access keys; boto3 reads them from its environment."""

from dataclasses import dataclass
import os
from pathlib import Path
from urllib.parse import urlparse


@dataclass(frozen=True)
class Settings:
    bucket: str = "mlops26-course-bucket"
    key: str = "prepared/listings.csv"
    endpoint_url: str | None = "https://storage.yandexcloud.net"
    region: str = "ru-central1"
    target_column: str = "price"
    group_column: str = "listing_id"
    feature_columns: tuple[str, ...] = (
        "latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds",
        "minimum_nights", "neighbourhood_cleansed", "property_type", "room_type",
    )
    test_size: float = 0.2
    random_state: int = 42
    n_estimators: int = 150
    max_depth: int = 16
    min_samples_leaf: int = 2
    model_dir: Path = Path("artifacts")

    @classmethod
    def from_env(cls):
        bucket = os.getenv("S3_BUCKET", cls.bucket)
        key = os.getenv("S3_KEY", cls.key)
        uri = os.getenv("S3_URI", "").strip()
        if uri:
            parsed = urlparse(uri)
            if (parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/")
                    or parsed.query or parsed.fragment or parsed.username):
                raise ValueError("S3_URI must have the form s3://bucket/path/to/file.csv")
            bucket, key = parsed.netloc, parsed.path.lstrip("/")
        return cls(
            bucket=bucket, key=key,
            endpoint_url=os.getenv("S3_ENDPOINT_URL", cls.endpoint_url) or None,
            region=os.getenv("AWS_DEFAULT_REGION", cls.region),
            target_column=os.getenv("TARGET_COLUMN", cls.target_column).strip(),
            group_column=os.getenv("GROUP_COLUMN", cls.group_column).strip(),
            feature_columns=tuple(c.strip() for c in os.getenv("FEATURE_COLUMNS", ",".join(cls.feature_columns)).split(",") if c.strip()),
            test_size=float(os.getenv("TEST_SIZE", "0.2")),
            random_state=int(os.getenv("RANDOM_STATE", "42")),
            n_estimators=int(os.getenv("N_ESTIMATORS", "150")),
            max_depth=int(os.getenv("MAX_DEPTH", "16")),
            min_samples_leaf=int(os.getenv("MIN_SAMPLES_LEAF", "2")),
            model_dir=Path(os.getenv("MODEL_DIR", "artifacts")),
        )

    def validate_training(self):
        if not self.target_column or not self.feature_columns:
            raise ValueError("TARGET_COLUMN and FEATURE_COLUMNS must not be empty.")
        if len(set(self.feature_columns)) != len(self.feature_columns):
            raise ValueError("FEATURE_COLUMNS contains duplicate names.")
        if self.target_column in self.feature_columns:
            raise ValueError("The target must not be included in FEATURE_COLUMNS.")
        if not self.group_column or self.group_column in self.feature_columns:
            raise ValueError("GROUP_COLUMN must identify listings and must not be a model feature.")
        if not 0 < self.test_size < 1:
            raise ValueError("TEST_SIZE must be between 0 and 1.")
        if min(self.n_estimators, self.max_depth, self.min_samples_leaf) < 1:
            raise ValueError("Model hyperparameters must be positive integers.")
