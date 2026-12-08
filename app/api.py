"""FastAPI model server. Run from the repo root:
GENIMAGE_PROJECT_ROOT=/path/to/genimage_project uvicorn app.api:app --port 8000"""
# Refs: FastAPI (fastapi.tiangolo.com)
from __future__ import annotations

import base64
import io
import os

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from app.common import build_service

svc, ROOT = build_service(os.environ.get("GENIMAGE_PROJECT_ROOT"), os.environ.get("GENIMAGE_MODELS"),
                          os.environ.get("GENIMAGE_DEVICE", "auto"), os.environ.get("GENIMAGE_NO_LOG") != "1",
                          os.environ.get("GENIMAGE_ALLOW_UNTRAINED") == "1")
app = FastAPI(title="GenImage fake detector", version="0.1")
MAX_BYTES = 20 * 1024 * 1024


@app.get("/health")
def health():
    return {"status": "ok", "models": {n: d.version for n, d in svc.detectors.items()}}


@app.get("/models")
def models():
    return [{"name": n, "label": d.label, "kind": d.kind, "version": d.version,
             "can_explain": getattr(d, "can_explain", False)} for n, d in svc.detectors.items()]


@app.post("/predict")
async def predict(file: UploadFile = File(...), model: str | None = Query(None),
                  threshold: float | None = Query(None, ge=0, le=1), explain: bool = False):
    name = model or next(iter(svc.detectors))
    if name not in svc.detectors:
        raise HTTPException(404, f"unknown model {name}, have {list(svc.detectors)}")
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "image larger than 20 MB")
    try:
        r = svc.predict(raw, name, threshold, explain=explain, source="api")
    except UnidentifiedImageError:
        raise HTTPException(415, "not an image")
    r.pop("processed")
    if "gradcam" in r:
        buf = io.BytesIO()
        Image.fromarray(r.pop("gradcam")).save(buf, format="PNG")
        r["gradcam_png_base64"] = base64.b64encode(buf.getvalue()).decode()
    return r
