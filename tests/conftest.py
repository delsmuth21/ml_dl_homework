"""Small shared fixtures; tests have no external network access."""

import socket
import numpy as np
import pandas as pd
import pytest
from mlops_project.config import Settings


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv('AWS_EC2_METADATA_DISABLED', 'true')
    monkeypatch.setenv('AWS_ACCESS_KEY_ID', 'testing')
    monkeypatch.setenv('AWS_SECRET_ACCESS_KEY', 'testing')
    monkeypatch.delenv('AWS_SESSION_TOKEN', raising=False)

    def blocked(*args, **kwargs):
        raise AssertionError('Network access is disabled in tests.')

    monkeypatch.setattr(socket, 'create_connection', blocked)
    monkeypatch.setattr(socket.socket, 'connect', blocked)


@pytest.fixture
def frame():
    rng = np.random.default_rng(42)
    area = rng.uniform(20, 120, 80)
    result = pd.DataFrame({'area':area, 'rooms':rng.integers(1,5,80),
                           'district':rng.choice(['north','south','centre'],80)})
    result['listing_id'] = np.repeat(np.arange(40), 2)
    result['price'] = 100 + 4*result.area + 30*result.rooms + rng.normal(0,3,80)
    result.loc[[1,4,8], 'area'] = np.nan
    result.loc[[2,5], 'district'] = None
    return result


@pytest.fixture
def settings(tmp_path):
    return Settings(target_column='price', feature_columns=('area','rooms','district'),
                    n_estimators=8, max_depth=5, model_dir=tmp_path)


