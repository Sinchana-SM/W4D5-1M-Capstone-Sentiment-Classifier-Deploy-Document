"""Sentiment REST API. Run: uvicorn app:app --reload"""
import os
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints
from typing_extensions import Annotated

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20_000)]


class Reviews(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=100)


class Result(BaseModel):
    sentiment: str
    positive_probability: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the saved pipeline once. Only load model files that you trust."""
    path = os.getenv("MODEL_PATH", "models/model.joblib")
    app.state.bundle = joblib.load(path) if os.path.exists(path) else None
    yield


app = FastAPI(title="Sentiment Classifier", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_loaded": request.app.state.bundle is not None}


@app.post("/predict", response_model=list[Result])
def predict(reviews: Reviews, request: Request):
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(503, "Model not loaded. Run train.py, then restart.")
    probabilities = bundle["model"].predict_proba(reviews.texts)[:, 1]
    return [Result(sentiment="positive" if p >= 0.5 else "negative",
                   positive_probability=float(p)) for p in probabilities]
