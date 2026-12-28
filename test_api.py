"""API tests using a tiny model, so no dataset download is needed."""
import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from app import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    model = make_pipeline(TfidfVectorizer(), LogisticRegression(C=10))
    model.fit(["great film", "loved it", "awful film", "hated it"], [1, 1, 0, 0])
    joblib.dump({"name": "tiny", "model": model}, tmp_path / "model.joblib")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "model.joblib"))
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["model_loaded"] is True


def test_predict(client):
    res = client.post("/predict", json={"texts": ["great, loved it", "awful, hated it"]})
    assert [r["sentiment"] for r in res.json()] == ["positive", "negative"]


@pytest.mark.parametrize("payload", [{}, {"texts": []}, {"texts": ["   "]}, {"texts": [5]}])
def test_invalid_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_missing_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "none.joblib"))
    with TestClient(app) as c:
        assert c.post("/predict", json={"texts": ["ok"]}).status_code == 503
