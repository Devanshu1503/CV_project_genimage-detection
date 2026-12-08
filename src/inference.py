"""Serving code: same preprocessing as training, load a trained detector, score + Grad-CAM, log."""
# Refs: Grommelt et al. 2024 (why uploads get the same crop/224/JPEG q96 as training), arXiv 2403.17608
from __future__ import annotations

import hashlib
import io
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from . import datasets as ds
from .image_utils import estimate_jpeg_quality, preprocess_image


def preprocess_upload(img: Image.Image, size: int = 224, quality: int = 96, subsampling: str = "4:2:0",
                      resample: str = "bicubic") -> Image.Image:
    """In-memory version of image_utils.process_file, gives the same pixels."""
    buf = io.BytesIO()
    preprocess_image(img, size, resample).save(buf, format="JPEG", quality=quality,
                                               subsampling=subsampling, optimize=False)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def input_info(raw: bytes) -> dict:
    """What we log about an upload (never the image itself)."""
    info = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "format": None,
            "width": None, "height": None, "jpeg_quality": None}
    try:
        im = Image.open(io.BytesIO(raw))
        q, _ = estimate_jpeg_quality(im)
        info.update(format=im.format, width=im.width, height=im.height,
                    jpeg_quality=None if np.isnan(q) else q)
    except Exception:
        pass
    return info


def file_version(path: str | Path) -> str:
    """First 12 hex of the checkpoint sha256, used as model version."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:12]


def pick_device(device: str = "auto") -> str:
    import torch
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def verdict(p_fake: float, threshold: float = 0.5, band: float = 0.0) -> str:
    if abs(p_fake - threshold) < band:
        return "uncertain"
    return "fake" if p_fake >= threshold else "real"


class ResNetDetector:
    """Fine-tuned ResNet-50 (nb 03 / 08 best.pt), eval = center crop 192 of the 224 image."""
    kind = "resnet50"
    can_explain = True

    def __init__(self, ckpt: str | Path | None, crop_size: int = 192, device: str = "cpu",
                 name: str = "resnet50", label: str | None = None, model=None):
        import torch
        from .models import build_resnet50
        self.name, self.label, self.device = name, label or name, device
        self.model = model if model is not None else build_resnet50(weights=None)
        if ckpt is not None:
            st = torch.load(ckpt, map_location="cpu", weights_only=False)
            self.model.load_state_dict(st["model"])
            self.version = file_version(ckpt)
            self.meta = {"epoch": st.get("epoch"), "val_auroc": st.get("val_auroc")}
        else:  # untrained, only for tests / smoke runs
            self.version, self.meta = "untrained", {}
        self.model.to(device).eval()
        self.tf = ds.resnet_transforms(crop_size, train=False)
        self._lock = threading.Lock()  # grad-cam hooks are not thread safe

    def score(self, imgs: list[Image.Image]) -> np.ndarray:
        import torch
        x = torch.stack([self.tf(im) for im in imgs]).to(self.device)
        with torch.no_grad():
            return torch.sigmoid(self.model(x).squeeze(1).float()).cpu().numpy()

    def explain(self, img: Image.Image, sign: str = "fake") -> tuple[np.ndarray, float]:
        """Grad-CAM overlay (uint8, crop_size x crop_size) and P(fake)."""
        from .gradcam import GradCAM, get_layer, overlay, to_uint8
        x = self.tf(img).unsqueeze(0).to(self.device)
        with self._lock:
            cam = GradCAM(self.model, get_layer(self.model, "layer4"))
            try:
                cams, probs = cam(x, sign=sign)
            finally:
                cam.remove()
        return overlay(to_uint8(x[0]), cams[0]), float(probs[0])


class ProbeDetector:
    """Frozen CLIP / DINOv2 + logistic regression (nb 03 / 08 .joblib)."""
    can_explain = False

    def __init__(self, kind: str, ckpt: str | Path | None, cfg: dict, device: str = "cpu",
                 name: str | None = None, label: str | None = None, extractor=None, clf=None):
        import joblib
        self.kind, self.name, self.device = kind, name or kind, device
        self.label = label or self.name
        self.clf = clf if clf is not None else joblib.load(ckpt)
        self.version = file_version(ckpt) if ckpt is not None else "untrained"
        self.meta = {}
        if extractor is None:
            from .models import build_feature_extractor
            extractor = build_feature_extractor(kind, cfg)
        self.extractor = extractor.to(device).eval()
        self.tf = ds.feature_transforms(kind, cfg["preprocess"]["image_size"])

    def score(self, imgs: list[Image.Image]) -> np.ndarray:
        import torch
        x = torch.stack([self.tf(im) for im in imgs]).to(self.device)
        with torch.no_grad():
            z = self.extractor(x).float().cpu().numpy()
        return self.clf.predict_proba(z)[:, 1]


def load_detector(name: str, cfg: dict, project_root: str | Path, device: str = "cpu"):
    """Build a detector from cfg['mlops']['models'][name]."""
    m = cfg["mlops"]["models"][name]
    ckpt = Path(project_root) / m["ckpt"]
    if not ckpt.exists():
        raise FileNotFoundError(f"{name}: checkpoint not found at {ckpt}")
    if m["kind"] == "resnet50":
        return ResNetDetector(ckpt, cfg["training"]["resnet50"]["crop_size"], device, name, m.get("label"))
    return ProbeDetector(m["kind"], ckpt, cfg, device, name, m.get("label"))


class PredictionLog:
    """Append-only jsonl, one file per UTC day. Hashes + scores only, no pixels."""

    def __init__(self, log_dir: str | Path | None):
        self.dir = Path(log_dir) if log_dir else None
        self._lock = threading.Lock()

    def write(self, rec: dict) -> None:
        if self.dir is None:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        f = self.dir / f"predictions_{rec['ts'][:10]}.jsonl"
        with self._lock, open(f, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")


def read_logs(log_dir: str | Path):
    """All prediction logs as one DataFrame."""
    import pandas as pd
    files = sorted(Path(log_dir).glob("predictions_*.jsonl"))
    rows = [json.loads(line) for f in files for line in f.read_text(encoding="utf-8").splitlines() if line]
    df = pd.DataFrame(rows)
    if len(df):
        df["ts"] = pd.to_datetime(df["ts"])
    return df


class Service:
    """What the demo and the API call: preprocess -> score -> verdict -> log."""

    def __init__(self, detectors: dict, cfg: dict, log: PredictionLog | None = None):
        self.detectors, self.cfg = detectors, cfg
        self.pp = cfg["preprocess"]
        self.threshold = cfg["mlops"]["threshold"]
        self.band = cfg["mlops"]["uncertain_band"]
        self.log = log or PredictionLog(None)

    def predict(self, raw: bytes, model: str, threshold: float | None = None, explain: bool = False,
                source: str = "api") -> dict:
        t0 = time.perf_counter()
        det = self.detectors[model]
        thr = self.threshold if threshold is None else float(threshold)
        img = preprocess_upload(Image.open(io.BytesIO(raw)), self.pp["image_size"], self.pp["jpeg_quality"],
                                self.pp["jpeg_subsampling"], self.pp["resample"])
        p = float(det.score([img])[0])
        out = {"request_id": uuid.uuid4().hex, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "model": det.name, "model_version": det.version, "p_fake": p, "threshold": thr,
               "verdict": verdict(p, thr, self.band), "source": source}
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        out["input"] = input_info(raw)
        self.log.write(out)
        out["processed"] = img
        if explain:
            exp = self.detectors.get(self.cfg["mlops"]["explainer"], det)
            if getattr(exp, "can_explain", False):
                out["gradcam"], out["gradcam_p_fake"] = exp.explain(img)
                out["gradcam_model"] = exp.name
        return out
