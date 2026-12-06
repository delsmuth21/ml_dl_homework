"""Load a trained Pipeline once at startup; never train inside the API."""

from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr

from .modeling import load_pipeline


Scalar = StrictStr | StrictInt | StrictFloat | StrictBool | None


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    records: list[dict[str, Scalar]] = Field(min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    predictions: list[float]


def create_app(model_path: str | Path | None = None):
    @asynccontextmanager
    async def lifespan(app):
        path = Path(model_path) if model_path is not None else Path(os.getenv("MODEL_DIR", "artifacts")) / "model.pkl"
        if not path.is_file():
            raise RuntimeError(f"Model not found at {path}. Run the train service first.")
        app.state.pipeline = load_pipeline(path)
        yield
        del app.state.pipeline

    app = FastAPI(title="MLOps regression API", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/schema")
    def schema(request: Request):
        fitted = request.app.state.pipeline.named_steps["schema"]
        return {
            "numeric_features": fitted.numeric_columns_,
            "categorical_features": fitted.categorical_columns_,
            "null_values_allowed": True,
            "max_records": 1000,
        }

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request):
        pipeline = request.app.state.pipeline
        expected = set(pipeline.named_steps["schema"].feature_names_in_)
        for index, record in enumerate(payload.records):
            missing, extra = expected - set(record), set(record) - expected
            if missing or extra:
                raise HTTPException(status_code=422, detail={
                    "record": index, "missing_features": sorted(missing),
                    "unexpected_features": sorted(extra),
                })
        try:
            result = pipeline.predict(pd.DataFrame(payload.records))
        except (ValueError, TypeError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        if not np.isfinite(result).all():
            raise HTTPException(status_code=500, detail="The model returned non-finite predictions.")
        return {"predictions": result.tolist()}

    return app


app = create_app()
