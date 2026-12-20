"""Batch size, feature order and model lifecycle contracts."""

from io import BytesIO
from unittest.mock import Mock
import socket

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestRegressor

from mlops_project import api as api_module
from mlops_project.data import prepare_data, read_s3_csv
from mlops_project.modeling import make_pipeline, save_pipeline


@pytest.mark.parametrize('count', [1, 3, 7])
def test_one_prediction_per_record(frame, settings, count):
    X, y, _, _ = prepare_data(frame, settings)
    pipeline = make_pipeline(settings).fit(X, y)
    predictions = pipeline.predict(X.iloc[:count])
    assert predictions.shape == (count,)
    assert np.isfinite(predictions).all()


def test_input_column_order_does_not_change_prediction(frame, settings):
    X, y, _, _ = prepare_data(frame, settings)
    pipeline = make_pipeline(settings).fit(X, y)
    expected = pipeline.predict(X.iloc[:4])
    reordered = X.iloc[:4].loc[:, list(reversed(X.columns))]
    np.testing.assert_allclose(pipeline.predict(reordered), expected, atol=1e-12)


def test_api_loads_once_and_never_fits(frame, settings, monkeypatch):
    X, y, _, _ = prepare_data(frame, settings)
    path = settings.model_dir / 'model.pkl'
    save_pipeline(make_pipeline(settings).fit(X, y), path)
    original_load = api_module.load_pipeline
    load = Mock(wraps=original_load)
    monkeypatch.setattr(api_module, 'load_pipeline', load)

    def forbid_fit(*args, **kwargs):
        raise AssertionError('API must not train a model.')

    monkeypatch.setattr(RandomForestRegressor, 'fit', forbid_fit)
    with TestClient(api_module.create_app(path)) as client:
        for area in (30, 60, 90):
            response = client.post('/predict', json={
                'records': [{'area': area, 'rooms': 2, 'district': 'north'}]})
            assert response.status_code == 200
            assert len(response.json()['predictions']) == 1
    load.assert_called_once_with(path)


@pytest.mark.parametrize('payload', [b'price\n', b'\xff'])
def test_s3_body_closed_on_invalid_csv(payload, settings):
    body = BytesIO(payload)
    client = Mock()
    client.get_object.return_value = {'Body': body}
    with pytest.raises(ValueError):
        read_s3_csv(settings, client=client)
    assert body.closed
    client.get_object.assert_called_once_with(Bucket=settings.bucket, Key=settings.key)


def test_missing_feature_rejected(frame, settings):
    with pytest.raises(ValueError, match='Columns absent'):
        prepare_data(frame.drop(columns='area'), settings)


def test_network_is_disabled():
    with pytest.raises(AssertionError, match='Network access is disabled'):
        socket.create_connection(('example.org', 443))
