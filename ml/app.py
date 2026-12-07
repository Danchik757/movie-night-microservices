import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ml.recommender import build_model, empty_model, recommend as make_recommendations

config = json.loads(Path(__file__).with_name("config.json").read_text())
ARTIFACT = Path(os.environ.get("MODEL_PATH", config["artifact"]))
MODEL_METHOD = config["method"]
app = FastAPI(title="Movie Night ML")


class TrainData(BaseModel):
    movies: list[dict]
    ratings: list[dict]


class Choice(BaseModel):
    movieId: int
    rating: float = Field(ge=0.5, le=5)


class RecommendRequest(BaseModel):
    choices: list[Choice] = Field(min_length=1)
    limit: int = Field(10, ge=1, le=30)


def load_model() -> dict:
    model = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    # Older saved artifacts did not record their status, but contain a trained model.
    if "status" not in model and model.get("movies"):
        model["status"] = "trained"
    return model


def save_model(model: dict) -> None:
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    temporary = ARTIFACT.with_suffix(ARTIFACT.suffix + ".tmp")
    temporary.write_text(json.dumps(model, ensure_ascii=False), encoding="utf-8")
    temporary.replace(ARTIFACT)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/models")
def create_model():
    if ARTIFACT.exists():
        model = load_model()
    else:
        model = empty_model(MODEL_METHOD)
        save_model(model)
    return {"model": MODEL_METHOD, "status": model["status"]}


@app.post("/train")
def train(data: TrainData):
    if not ARTIFACT.exists():
        raise HTTPException(409, "Сначала создайте модель запросом POST /models")
    try:
        model = build_model(data.movies, data.ratings, method=MODEL_METHOD)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    save_model(model)
    return {"status": "trained", "movies": len(model["movies"]), "ratings": len(data.ratings)}


@app.get("/summary")
def summary():
    if not ARTIFACT.exists():
        return {"status": "untrained"}
    model = load_model()
    result = {"status": model["status"], "method": model.get("method", MODEL_METHOD)}
    if model["status"] == "trained":
        result.update(
            movies=len(model["movies"]),
            ratings=model["ratings_count"],
            description="item-item co-occurrence with genre fallback",
        )
    return result


@app.post("/recommend")
def recommend(request: RecommendRequest):
    if not ARTIFACT.exists():
        raise HTTPException(409, "Сначала создайте и обучите модель")
    model = load_model()
    if model["status"] != "trained":
        raise HTTPException(409, "Модель ещё не обучена")
    try:
        items = make_recommendations(model, [choice.model_dump() for choice in request.choices], request.limit)
    except KeyError as exc:
        raise HTTPException(404, f"Фильм {exc.args[0]} не найден") from exc
    return {"items": items}
