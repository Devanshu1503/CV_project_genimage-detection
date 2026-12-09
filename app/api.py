"""FastAPI server: the lab UI at / plus a JSON API. Run from the repo root:
GENIMAGE_PROJECT_ROOT=/path/to/genimage_project uvicorn app.api:app --port 8000"""
# Refs: FastAPI (fastapi.tiangolo.com), Grad-CAM arXiv 1610.02391
from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import matplotlib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app.common import build_hub
from src.inference import PredictionLog, Service, jpeg_backend

hub, cfg, ROOT = build_hub(os.environ.get("GENIMAGE_PROJECT_ROOT"), os.environ.get("GENIMAGE_MODELS"),
                           os.environ.get("GENIMAGE_DEVICE", "auto"),
                           os.environ.get("GENIMAGE_ALLOW_UNTRAINED") == "1", background=True)
M = cfg["mlops"]
svc = Service(hub.detectors, cfg, PredictionLog(None if os.environ.get("GENIMAGE_NO_LOG") == "1"
                                                else ROOT / M["log_dir"]))
STATIC = Path(__file__).parent / "static"
MAX_BYTES = 20 * 1024 * 1024
app = FastAPI(title="GenImage fake detector", version="0.2")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def no_stale_ui(request, call_next):
    # browsers revalidate the UI files, so a git pull shows up on reload
    resp = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


def _data_url(img, fmt="JPEG", **kw) -> str:
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def _heat_rgba(cam: np.ndarray) -> np.ndarray:
    """Grad-CAM map -> turbo colours, transparent where the map is low."""
    rgba = matplotlib.colormaps["turbo"](cam)
    rgba[..., 3] = np.clip(cam, 0, 1) ** 0.8 * 0.95
    return (rgba * 255).round().astype(np.uint8)


def _fft_rgb(spec) -> np.ndarray | None:
    if spec is None:
        return None
    lo, hi = np.percentile(spec, [1, 99.7])
    return (matplotlib.colormaps["magma"](np.clip((spec - lo) / (hi - lo + 1e-8), 0, 1))[..., :3] * 255
            ).round().astype(np.uint8)


async def _read(file: UploadFile) -> bytes:
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "image larger than 20 MB")
    try:
        Image.open(io.BytesIO(raw)).verify()
    except Exception:
        raise HTTPException(415, "not an image")
    return raw


def _ready(models: str | None) -> list[str]:
    names = [m for m in (models or "").split(",") if m] or list(hub.detectors)
    bad = [m for m in names if m not in hub.detectors]
    if bad:
        raise HTTPException(409, f"not loaded: {bad}, status {[hub.status.get(b, 'unknown') for b in bad]}")
    return names


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "device": hub.device, "models": hub.status, "jpeg": jpeg_backend()}


@app.get("/api/models")
def models():
    out = []
    for n, m in M["models"].items():
        d = hub.detectors.get(n)
        out.append({"name": n, "label": m["label"], "kind": m["kind"], "problem": m.get("problem"),
                    "role": m.get("role"), "blurb": m.get("blurb"), "card": m.get("card", {}),
                    "status": hub.status.get(n, "not configured"), "error": hub.errors.get(n),
                    "version": getattr(d, "version", None), "can_explain": bool(getattr(d, "can_explain", False)),
                    "deployed": n == M["champion"]})
    return {"device": hub.device, "threshold": M["threshold"], "band": M["uncertain_band"], "jpeg": jpeg_backend(), "models": out}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), models: str | None = Form(None), steps: str = Form("[]"),
                  threshold: float | None = Form(None)):
    raw = await _read(file)
    r = svc.analyze(raw, _ready(models), json.loads(steps), threshold, explain=True, source="lab")
    fft = _fft_rgb(r["fft"])
    return {"model_input": _data_url(r["image"], quality=95),
            "fft": _data_url(fft, "PNG") if fft is not None else None,
            "cams": {n: {"crop": _data_url(c["crop"], quality=95), "heat": _data_url(_heat_rgba(c["cam"]), "PNG")}
                     for n, c in r["cams"].items()},
            "results": r["results"], "input": r["input"], "threshold": r["threshold"], "band": r["band"]}


@app.post("/api/stress")
async def stress(file: UploadFile = File(...), models: str | None = Form(None), family: str = Form("jpeg")):
    if family not in M["stress"]:
        raise HTTPException(400, f"family must be one of {list(M['stress'])}")
    raw = await _read(file)
    return svc.stress(raw, _ready(models), family, M["stress"][family])


_samples = None


def _sample_table():
    """Fixed gallery of test images (seed 42), needs manifests/ from the project folder."""
    global _samples
    if _samples is None:
        from src.datasets import load_index
        from src.config import generator_names
        try:
            idx = load_index(ROOT / "manifests")
        except FileNotFoundError:
            _samples = []
            return _samples
        names = generator_names(cfg)
        t = idx.loc[idx["split_set"] == "test"]
        t = t.groupby(["generator", "y"]).sample(M["samples_per_cell"], random_state=cfg["project"]["seed"])
        _samples = [{"id": str(r.sample_id), "generator": r.generator, "generator_name": names.get(r.generator, r.generator),
                     "y": int(r.y), "raw": r.raw_relpath, "processed": r.processed_relpath} for r in t.itertuples()]
    return _samples


@app.get("/api/samples")
def samples():
    return [{k: s[k] for k in ["id", "generator", "generator_name", "y"]} for s in _sample_table()]


@app.get("/api/sample")
def sample_file(id: str = Query(...), kind: str = Query("thumb")):  # ids contain "/", so a query param
    sid = id
    s = next((s for s in _sample_table() if s["id"] == sid), None)
    if s is None or kind not in {"thumb", "raw"}:
        raise HTTPException(404)
    # thumbs are the processed 224 JPEGs, so they don't leak format or size
    p = ROOT / (s["processed"] if kind == "thumb" else s["raw"])
    return Response(p.read_bytes(), media_type="image/jpeg" if kind == "thumb" else "application/octet-stream")


@app.post("/predict")
async def predict(file: UploadFile = File(...), model: str | None = Query(None),
                  threshold: float | None = Query(None, ge=0, le=1), explain: bool = False):
    name = model or (M["champion"] if M["champion"] in hub.detectors else next(iter(hub.detectors), None))
    if name not in hub.detectors:
        raise HTTPException(404, f"unknown or not loaded model {name}, have {list(hub.detectors)}")
    raw = await _read(file)
    try:
        r = svc.predict(raw, name, threshold, explain=explain, source="api")
    except UnidentifiedImageError:
        raise HTTPException(415, "not an image")
    r.pop("processed")
    if "gradcam" in r:
        r["gradcam_png_base64"] = _data_url(r.pop("gradcam"), "PNG").split(",", 1)[1]
    return r
