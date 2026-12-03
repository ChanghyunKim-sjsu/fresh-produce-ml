"""FastAPI app: predictions, evaluation results, model list, and the built web pages.

Run from the repository root:
    uvicorn api.main:create_app --factory --port 8000

Settings come from environment variables: MODELS_DIR, MODEL_VERSION (default: the
newest package), REPORTS_DIR and WEB_DIR.

There is deliberately no retraining endpoint: a public one would let anyone start
paid compute. Retraining is a command (see README).
"""

import base64
import io
import json
import logging
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image

from freshml.inference import BadPhoto, Predictor, load_photo
from freshml.registry import list_packages

ROOT = Path(__file__).resolve().parents[1]
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
log = logging.getLogger("uvicorn.error")


def data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def create_app(models_dir: Path | None = None, reports_dir: Path | None = None,
               web_dir: Path | None = None, version: str | None = None) -> FastAPI:
    models_dir = Path(models_dir or os.environ.get("MODELS_DIR", ROOT / "models"))
    reports_dir = Path(reports_dir or os.environ.get("REPORTS_DIR", ROOT / "reports"))
    web_dir = Path(web_dir or os.environ.get("WEB_DIR", ROOT / "web" / "dist"))
    version = version or os.environ.get("MODEL_VERSION")

    packages = list_packages(models_dir)
    if version is None and packages:
        version = packages[0]["version"]
    predictor = None
    if version is not None:
        # A version that was asked for but is missing is a setup error: fail at start.
        predictor = Predictor(models_dir / version)
        log.info("serving model %s", version)
    else:
        log.warning("no model package in %s; /predict is unavailable", models_dir)

    app = FastAPI(title="Fresh Produce Freshness Classifier")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_version": version}

    @app.get("/models")
    def models() -> dict:
        keys = ("version", "created", "run", "model", "image_size", "temperature",
                "uncertain_threshold", "validation", "weights_sha256")
        return {"models": [
            {**{key: card.get(key) for key in keys}, "active": card["version"] == version}
            for card in list_packages(models_dir)
        ]}

    @app.get("/metrics")
    def evaluation() -> dict:
        report = read_json(reports_dir / "metrics.json")
        if report is None:
            raise HTTPException(404, "No evaluation results. Run python -m freshml.evaluate.")
        return {
            "evaluation": report,
            "backbones": read_json(reports_dir / "metrics" / "backbones.json"),
            "ablations": read_json(reports_dir / "metrics" / "ablations.json"),
            "tuning": read_json(reports_dir / "metrics" / "tuning.json"),
            "benchmark": read_json(reports_dir / "metrics" / "benchmark.json"),
        }

    # A plain function, so FastAPI runs it in a worker thread and stays responsive.
    @app.post("/predict")
    def predict(file: UploadFile) -> dict:
        if predictor is None:
            raise HTTPException(503, "No model is installed on the server.")
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "The file is larger than 10 MB.")
        try:
            photo = load_photo(data)
        except BadPhoto as error:
            raise HTTPException(415, str(error)) from error
        result, images = predictor.predict(photo)
        return {**result, "images": {name: data_url(image) for name, image in images.items()}}

    if (reports_dir / "figures").is_dir():
        app.mount("/figures", StaticFiles(directory=reports_dir / "figures"), name="figures")
    if web_dir.is_dir():  # mounted last so the routes above take priority
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app
