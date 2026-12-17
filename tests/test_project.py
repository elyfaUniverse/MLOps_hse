import pickle
from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import train
from api import app


@pytest.fixture
def tiny_data():
    X = pd.DataFrame({
        "latitude": [51.50, 51.51, 51.52, 51.53, 51.54, 51.55],
        "longitude": [-0.10] * 6,
        "accommodates": [2, 2, 4, 2, 4, 6],
        "bathrooms": [None, 1, 1, 2, 2, 2],
        "bedrooms": [1, 1, 2, 1, 2, 3],
        "beds": [1, 1, 2, 1, 2, 3],
        "minimum_nights": [1, 2, 2, 3, 2, 1],
        "neighbourhood_cleansed": ["Barnet", "Camden"] * 3,
        "property_type": ["Entire bungalow", "Entire rental unit"] * 3,
        "room_type": ["Private room", "Entire home/apt"] * 3,
    })
    y = pd.Series([80, 110, 140, 95, 160, 200], name="price")
    return X, y


@pytest.fixture
def fitted_pipeline(tiny_data):
    X, y = tiny_data
    pipeline = train.build_pipeline()
    pipeline.set_params(model__n_estimators=3, model__n_jobs=1)
    return pipeline.fit(X, y)


@pytest.fixture
def model_file(tmp_path, fitted_pipeline):
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps(fitted_pipeline))
    return path


def test_read_s3_csv(monkeypatch):
    body = BytesIO(b"listing_id,price\n0007,125.0\n")
    s3 = Mock()
    s3.get_object.return_value = {"Body": body}

    monkeypatch.setenv("S3_ENDPOINT_URL", "https://example.invalid")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ru-central1")
    monkeypatch.setattr(train.boto3, "client", Mock(return_value=s3))

    df = train.read_s3_csv("test-bucket", "train.csv")

    assert df.loc[0, "listing_id"] == "0007"
    assert df.loc[0, "price"] == 125.0
    assert body.closed
    s3.get_object.assert_called_once_with(
        Bucket="test-bucket", Key="train.csv"
    )


def test_pipeline_transforms_and_predicts(tiny_data, fitted_pipeline):
    X, _ = tiny_data
    sample = X.iloc[:2].copy()
    sample.loc[sample.index[0], "room_type"] = "Новая категория"

    prepared = fitted_pipeline.named_steps["preprocess"].transform(sample)
    predictions = fitted_pipeline.predict(sample)

    assert prepared.shape[0] == len(sample)
    assert np.isfinite(prepared).all()
    assert predictions.shape == (len(sample),)


def test_model_round_trip(tiny_data, fitted_pipeline, model_file):
    X, _ = tiny_data
    loaded = pickle.loads(model_file.read_bytes())
    np.testing.assert_allclose(loaded.predict(X), fitted_pipeline.predict(X))


def test_post_predict(monkeypatch, tiny_data, fitted_pipeline, model_file):
    X, _ = tiny_data
    payload = X.iloc[[0]].to_dict(orient="records")[0]
    payload["bathrooms"] = None
    monkeypatch.setenv("MODEL_PATH", str(model_file))

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    expected = fitted_pipeline.predict(pd.DataFrame([payload]))[0]
    assert response.status_code == 200
    assert response.json()["price"] == pytest.approx(expected)