"""HTTP API for the final random forest.

uv run --group api uvicorn backend.main:app --reload
"""

import random
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from backend.predictor import Predictor
from backend.schemas import Passenger
from backend.train import ARTIFACT


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not ARTIFACT.exists():
        raise RuntimeError(
            f"No model at {ARTIFACT}. Run `python -m backend.train` first."
        )
    app.state.predictor = Predictor(ARTIFACT)
    yield


app = FastAPI(
    title="Airline passenger satisfaction",
    lifespan=lifespan,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/model")
def model(request: Request) -> dict:
    """Test-split scores and feature importances of the model being served."""
    predictor: Predictor = request.app.state.predictor
    return {
        "trees": len(predictor.trees),
        "metrics": predictor.metrics,
        "importance": predictor.importance(),
    }


@app.get("/api/passengers/random")
def random_passenger(request: Request) -> dict:
    """A real passenger from the test split, with their actual answer."""
    return random.choice(request.app.state.predictor.passengers)


@app.post("/api/predict")
def predict(passenger: Passenger, request: Request) -> dict:
    return request.app.state.predictor.predict(passenger)


@app.post("/api/trees/{index}/path")
def tree_path(index: int, passenger: Passenger, request: Request) -> dict:
    predictor: Predictor = request.app.state.predictor
    if not 0 <= index < len(predictor.trees):
        raise HTTPException(404, f"Tree must be from 0 to {len(predictor.trees) - 1}.")
    return predictor.tree_path(index, passenger)
