import json
import os
from pathlib import Path
from fastapi import FastAPI, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from common.net import request, url
from fastapi import HTTPException
from master.report import build_pdf

config = json.loads(Path(__file__).with_name("config.json").read_text())
BATCH_SIZE = int(config["batch_size"])
app = FastAPI(title=f"Кино на вечер — {config['role']}", description="Сценарии: " + ", ".join(config["scenarios"]))
browser_origins = os.environ.get("BROWSER_ORIGINS", "http://localhost:8080,http://127.0.0.1:8080").split(",")
app.add_middleware(CORSMiddleware, allow_origins=browser_origins, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


class Choice(BaseModel):
    movieId: int
    rating: float = Field(ge=0.5, le=5)


class RecommendInput(BaseModel):
    choices: list[Choice] = Field(min_length=1)
    limit: int = Field(10, ge=1, le=30)


async def record(action: str, details: dict):
    try:
        await request("POST", url("storage"), "/history", json={"action": action, "details": details})
    except HTTPException:
        # A failed history write must not cancel an otherwise successful scenario.
        pass


@app.get("/health")
async def health():
    result = {}
    for service in ("collector", "storage", "ml"):
        try:
            result[service] = await request("GET", url(service), "/health")
        except Exception as exc:
            result[service] = {"status": "error", "detail": str(exc)}
    return result


@app.get("/status")
async def status():
    return {"source": await request("GET", url("collector"), "/summary"), "storage": await request("GET", url("storage"), "/stats"), "model": await request("GET", url("ml"), "/summary")}


@app.post("/import/{kind}")
async def import_batch(kind: str, offset: int = Query(0, ge=0), limit: int = Query(BATCH_SIZE, ge=1, le=BATCH_SIZE)):
    batch = await request("GET", url("collector"), f"/batch/{kind}", params={"offset": offset, "limit": limit})
    saved = await request("POST", url("storage"), f"/{kind}/batch", json={"items": batch["items"]})
    await record("import", {"kind": kind, "offset": offset, "count": saved["saved"]})
    return {"kind": kind, "offset": offset, "total": batch["total"], **saved}


@app.post("/import-all")
async def import_all():
    result = {}
    for kind in ("movies", "ratings"):
        first = await request("GET", url("collector"), f"/batch/{kind}", params={"offset": 0, "limit": BATCH_SIZE})
        total_saved = 0
        for offset in range(0, first["total"], BATCH_SIZE):
            batch = first if offset == 0 else await request("GET", url("collector"), f"/batch/{kind}", params={"offset": offset, "limit": BATCH_SIZE})
            saved = await request("POST", url("storage"), f"/{kind}/batch", json={"items": batch["items"]})
            total_saved += saved["saved"]
        result[kind] = total_saved
    await record("import", {"kind": "all", **result})
    return result


@app.get("/movies")
async def movies(q: str = "", limit: int = Query(30, ge=1, le=100), offset: int = Query(0, ge=0)):
    result = await request("GET", url("storage"), "/movies", params={"q": q, "limit": limit, "offset": offset})
    if q:
        await record("search", {"query": q, "count": len(result["items"])})
    return result


@app.post("/train")
async def train():
    await request("POST", url("ml"), "/models")
    data = await request("GET", url("storage"), "/export")
    result = await request("POST", url("ml"), "/train", json=data)
    await record("train", {"movies": result["movies"], "ratings": result["ratings"]})
    return result


@app.post("/models")
async def create_model():
    return await request("POST", url("ml"), "/models")


@app.post("/recommend")
async def recommend(payload: RecommendInput):
    result = await request("POST", url("ml"), "/recommend", json=payload.model_dump())
    await record("recommend", {"choices": len(payload.choices), "results": len(result["items"])})
    return result


@app.get("/history")
async def history(limit: int = Query(20, ge=1, le=100)):
    return await request("GET", url("storage"), "/history", params={"limit": limit})


@app.post("/recommend/pdf")
async def recommendation_pdf(payload: RecommendInput):
    result = await request("POST", url("ml"), "/recommend", json=payload.model_dump())
    selected = []
    for choice in payload.choices:
        movie = await request("GET", url("storage"), f"/movies/{choice.movieId}")
        selected.append({"title": movie["title"], "rating": choice.rating})
    pdf = build_pdf(selected, result["items"])
    return Response(
        pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="movie-night-recommendations.pdf"'},
    )
