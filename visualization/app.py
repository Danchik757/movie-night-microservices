import json
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

config = json.loads(Path(__file__).with_name("config.json").read_text())
app = FastAPI(title="Movie Night Visualization")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def home():
    try:
        html = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
    except OSError as exc:
        raise HTTPException(503, "Страница интерфейса недоступна") from exc
    browser_url = os.environ.get("GATEWAY_BROWSER_URL", config["gateway_browser_url"])
    return html.replace("__MASTER_URL__", json.dumps(browser_url))
