"""Shared startup for the lab UI / API server and the Gradio demo."""
from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path

# PyTorch only. transformers 4.x imports TensorFlow if it is installed, and in Anaconda on macOS
# that import segfaults while DINOv2 / CLIP load (the server dies without an error message).
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_paths, load_config  # noqa: E402
from src.inference import (PredictionLog, ResNetDetector, Service, StandInDetector, jpeg_backend,  # noqa: E402
                           load_detector, pick_device)

# cheap models first so the UI is usable while CLIP ViT-L loads
LOAD_ORDER = {"resnet50": 0, "dinov2": 1, "clip": 2}


def base_args(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--project-root", default=os.environ.get("GENIMAGE_PROJECT_ROOT"),
                    help="folder with checkpoints/ (the shared genimage_project on Drive)")
    ap.add_argument("--models", default=os.environ.get("GENIMAGE_MODELS"),
                    help="comma list of names from config mlops.models")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-log", action="store_true", help="don't write prediction logs")
    ap.add_argument("--allow-untrained", action="store_true",
                    help="smoke test: stand-in models for missing checkpoints (scores are meaningless)")
    return ap


class ModelHub:
    """Loads detectors (in a background thread if asked) and tracks their status for the UI."""

    def __init__(self, cfg: dict, root: Path, names: list[str], device: str, standin: bool = False):
        self.cfg, self.root, self.device, self.standin = cfg, Path(root), device, standin
        models = cfg["mlops"]["models"]
        self.names = sorted(names, key=lambda n: LOAD_ORDER.get(models[n]["kind"], 9))
        self.detectors: dict = {}
        self.status = {n: "queued" for n in self.names}
        self.errors: dict = {}
        self._ext: dict = {}

    def _load_one(self, n: str) -> None:
        m = self.cfg["mlops"]["models"][n]
        self.status[n] = "loading"
        try:
            self.detectors[n] = load_detector(n, self.cfg, self.root, self.device, self._ext)
            self.status[n] = "ready"
            print(f"[serve] loaded {n} ({self.detectors[n].version}) on {self.device}")
        except FileNotFoundError as e:
            if self.standin:
                self.detectors[n] = StandInDetector(n, m["kind"], m.get("label"),
                                                    self.cfg["training"]["resnet50"]["crop_size"])
                self.status[n] = "stand-in"
                print(f"[serve] {n}: no checkpoint, using a STAND-IN (not a trained model)")
            else:
                self.status[n], self.errors[n] = "missing", str(e)
                print(f"[serve] skipped: {e}")
        except Exception as e:  # e.g. no internet for the HF backbone
            self.status[n], self.errors[n] = "error", f"{type(e).__name__}: {e}"
            print(f"[serve] {n} failed: {self.errors[n]}")

    def load_all(self, background: bool = False):
        def run():
            for n in self.names:
                self._load_one(n)
        if background:
            threading.Thread(target=run, daemon=True).start()
        else:
            run()
        return self


def build_hub(project_root=None, models=None, device="auto", allow_untrained=False, background=False):
    cfg = load_config()
    root = Path(project_root) if project_root else get_paths(cfg).project_root
    m = cfg["mlops"]
    names = [s.strip() for s in models.split(",")] if models else list(m["models"])
    jb = jpeg_backend()
    if not jb["matches_training"]:
        print(f"[serve] WARNING: Pillow uses JPEG lib {jb['version']}, not libjpeg-turbo like the Colab training runs. "
              "Scores can differ by ~0.05 (CLIP). Fix: pip install --force-reinstall pillow (PyPI wheel).")
    hub = ModelHub(cfg, root, names, pick_device(device), allow_untrained)
    return hub.load_all(background), cfg, root


def build_service(project_root=None, models=None, device="auto", log=True, allow_untrained=False):
    """Blocking load, used by the Gradio demo. Defaults to the deployed model + explainer."""
    cfg = load_config()
    m = cfg["mlops"]
    models = models or ",".join(dict.fromkeys([m["deployed"], m["explainer"]]))
    hub, cfg, root = build_hub(project_root, models, device, allow_untrained)
    if not hub.detectors:
        if not allow_untrained:
            raise SystemExit(f"No checkpoints found under {root}. Pass --project-root (the genimage_project "
                             "folder) or --allow-untrained for a smoke test.")
        hub.detectors["untrained"] = ResNetDetector(None, cfg["training"]["resnet50"]["crop_size"],
                                                    hub.device, "untrained")
    plog = PredictionLog(root / m["log_dir"] if log else None)
    return Service(hub.detectors, cfg, plog), root
