"""Offline verification only. Synthetic observations are NOT course results."""

from io import BytesIO
import json
from pathlib import Path
import pickle
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boto3
from botocore.response import StreamingBody
from botocore.stub import Stubber
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
import yaml

from mlops_project.api import create_app
from mlops_project.config import Settings
from mlops_project.data import prepare_data, read_s3_csv, split_data
from mlops_project.modeling import make_pipeline, save_pipeline, load_pipeline
from mlops_project.train import train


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


def s3_client():
    # Deliberately fake credentials prevent any attempt at ambient authentication.
    return boto3.client('s3', aws_access_key_id='testing', aws_secret_access_key='testing',
                        region_name='ru-central1', endpoint_url='https://storage.yandexcloud.net')


def stub_csv(client, frame, settings):
    data = frame.to_csv(index=False).encode()
    stub = Stubber(client)
    stub.add_response('get_object', {'Body':StreamingBody(BytesIO(data),len(data)),
                                    'ETag':'"synthetic-offline-fixture"'},
                      {'Bucket':settings.bucket,'Key':settings.key})
    return stub


def test_s3_boto3_and_stream_close(frame, settings):
    client = s3_client()
    with stub_csv(client, frame, settings) as stub:
        actual = read_s3_csv(settings, client=client)
        assert actual.shape == frame.shape
        assert actual.attrs['source']['etag'] == '"synthetic-offline-fixture"'
        stub.assert_no_pending_responses()


def test_data_cleaning_and_split(frame, settings):
    dirty = pd.concat([frame, frame.iloc[:2], frame.iloc[:1].assign(price='invalid')], ignore_index=True)
    X,y,groups,report = prepare_data(dirty,settings)
    assert len(X) == len(frame) == len(y)
    assert report['duplicate_rows_removed']==2
    assert report['invalid_targets_removed']==1
    a,b,c,d=split_data(X,y,groups,settings)
    assert set(a.index).isdisjoint(b.index)
    assert len(b)==16


def test_pipeline_roundtrip_unknown_category_and_missing_values(frame, settings):
    X,y,groups,_=prepare_data(frame,settings)
    xtrain,xtest,ytrain,ytest=split_data(X,y,groups,settings)
    pipeline=make_pipeline(settings).fit(xtrain,ytrain)
    before=pipeline.predict(xtest)
    save_pipeline(pipeline,settings.model_dir/'model.pkl')
    restored=load_pipeline(settings.model_dir/'model.pkl')
    np.testing.assert_allclose(before,restored.predict(xtest),rtol=1e-12,atol=1e-12)
    unseen=pd.DataFrame([{'area':None,'rooms':2,'district':'unseen'}])
    assert np.isfinite(restored.predict(unseen)).all()
    assert pipeline.named_steps['schema'].numeric_columns_ == ['area','rooms']


def test_preprocessor_uses_training_medians_only(settings):
    xtrain=pd.DataFrame({'area':[1.,2.,np.nan],'rooms':[1.,2.,3.],'district':['a','a','b']})
    pipeline=make_pipeline(settings).fit(xtrain,[10.,20.,30.])
    statistics=pipeline.named_steps['preprocessor'].named_transformers_['numeric'].named_steps['imputer'].statistics_
    np.testing.assert_allclose(statistics,[1.5,2.0])
    pipeline.predict(pd.DataFrame([{'area':100000.,'rooms':1.,'district':'c'}]))
    np.testing.assert_allclose(statistics,[1.5,2.0])


def test_all_missing_column_preserved(settings):
    X=pd.DataFrame({'area':[np.nan]*12,'rooms':list(range(12)),'district':[None]*12})
    model=make_pipeline(settings).fit(X,np.arange(12.))
    assert np.isfinite(model.predict(X)).all()


@pytest.fixture
def api(frame,settings):
    X,y,groups,_=prepare_data(frame,settings)
    model=make_pipeline(settings).fit(X,y)
    save_pipeline(model,settings.model_dir/'model.pkl')
    with TestClient(create_app(settings.model_dir/'model.pkl')) as client:
        yield client


def test_api_health_schema_predict(api):
    assert api.get('/health').json()=={'status':'ok'}
    assert api.get('/schema').json()['numeric_features']==['area','rooms']
    response=api.post('/predict',json={'records':[
        {'area':65,'rooms':2,'district':'north'},
        {'area':None,'rooms':2,'district':'unknown'},
    ]})
    assert response.status_code==200,response.text
    assert len(response.json()['predictions'])==2


@pytest.mark.parametrize('payload',[
    {'records':[]},
    {'records':[{'area':40,'district':'north'}]},
    {'records':[{'area':40,'rooms':1,'district':'north','price':200}]},
    {'records':[{'area':'not a number','rooms':1,'district':'north'}]},
    {'records':[{'area':[40],'rooms':1,'district':'north'}]},
    {'records':[{'area':40,'rooms':1,'district':'north'}],'extra':1},
])
def test_api_rejects_bad_request(api,payload):
    assert api.post('/predict',json=payload).status_code==422


def test_missing_model_fails_startup(tmp_path):
    with pytest.raises(RuntimeError,match='Model not found'):
        with TestClient(create_app(tmp_path/'missing.pkl')):
            pass


def test_batch_training_creates_artifacts(frame,settings):
    client=s3_client()
    with stub_csv(client,frame,settings):
        report=train(settings,client=client)
    assert report['source']['etag']=='"synthetic-offline-fixture"'
    for name in ['model.pkl','metrics.json','test_predictions.csv','example_request.json']:
        assert (settings.model_dir/name).is_file()
    assert report['model']['mae']>=0
    example=json.loads((settings.model_dir/'example_request.json').read_text())
    with TestClient(create_app(settings.model_dir/'model.pkl')) as api:
        assert api.post('/predict',json=example).status_code==200


def test_env_s3_uri_and_configuration(monkeypatch):
    monkeypatch.setenv('S3_URI','s3://example-bucket/prepared/file.csv')
    monkeypatch.setenv('TARGET_COLUMN','target')
    monkeypatch.setenv('FEATURE_COLUMNS','a, b')
    config=Settings.from_env()
    assert (config.bucket,config.key)==('example-bucket','prepared/file.csv')
    assert config.feature_columns==('a','b')
    config.validate_training()


def test_target_leakage_rejected():
    with pytest.raises(ValueError,match='target'):
        Settings(target_column='price',feature_columns=('price',)).validate_training()


def test_compose_contract():
    root=Path(__file__).resolve().parents[1]
    data=yaml.safe_load((root/'compose.yaml').read_text())
    train_service,api=data['services']['train'],data['services']['api']
    assert api['depends_on']['train']['condition']=='service_completed_successfully'
    assert train_service['volumes']==['model_artifacts:/artifacts']
    assert api['volumes']==['model_artifacts:/artifacts:ro']
    assert 'env_file' not in api
    assert train_service['env_file']==['${TRAIN_ENV_FILE:-.env}']
    assert '.env' in (root/'.dockerignore').read_text().splitlines()


def test_all_snapshots_of_listing_stay_in_one_partition(frame,settings):
    X,y,groups,_=prepare_data(frame,settings)
    a,b,c,d=split_data(X,y,groups,settings)
    assert set(groups.loc[a.index]).isdisjoint(groups.loc[b.index])
    assert groups.loc[a.index].nunique()==32
    assert groups.loc[b.index].nunique()==8


def test_missing_listing_id_rejected(frame,settings):
    frame.loc[0,'listing_id']=np.nan
    with pytest.raises(ValueError,match='identifiers'):
        prepare_data(frame,settings)


def test_nonpositive_target_removed(frame,settings):
    frame.loc[:1,'price']=[0,-1]
    X,y,groups,report=prepare_data(frame,settings)
    assert len(X)==78
    assert report['invalid_targets_removed']==2
    assert (y>0).all()
