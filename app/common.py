"""Shared startup for the Gradio demo and the FastAPI server."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_paths, load_config  # noqa: E402
from src.inference import PredictionLog, ResNetDetector, Service, load_detector, pick_device  # noqa: E402


def base_args(desc: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--project-root", default=os.environ.get("GENIMAGE_PROJECT_ROOT"),
                    help="folder with checkpoints/ (the shared genimage_project on Drive)")
    ap.add_argument("--models", default=os.environ.get("GENIMAGE_MODELS"),
                    help="comma list of names from config mlops.models, default champion + explainer")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-log", action="store_true", help="don't write prediction logs")
    ap.add_argument("--allow-untrained", action="store_true",
                    help="smoke test: fall back to an untrained ResNet if no checkpoint is found")
    return ap


def build_service(project_root=None, models=None, device="auto", log=True, allow_untrained=False):
    cfg = load_config()
    root = Path(project_root) if project_root else get_paths(cfg).project_root
    m = cfg["mlops"]
    names = [s.strip() for s in models.split(",")] if models else list(dict.fromkeys([m["champion"], m["explainer"]]))
    device = pick_device(device)
    dets = {}
    for n in names:
        try:
            dets[n] = load_detector(n, cfg, root, device)
            print(f"[serve] loaded {n} ({dets[n].version}) on {device}")
        except FileNotFoundError as e:
            print(f"[serve] skipped: {e}")
    if not dets:
        if not allow_untrained:
            raise SystemExit(f"No checkpoints found under {root}. Pass --project-root (the genimage_project "
                             "folder) or --allow-untrained for a smoke test.")
        print("[serve] WARNING: no checkpoints, using an UNTRAINED ResNet-50 (scores are meaningless)")
        dets["untrained"] = ResNetDetector(None, cfg["training"]["resnet50"]["crop_size"], device, "untrained")
    plog = PredictionLog(root / m["log_dir"] if log else None)
    return Service(dets, cfg, plog), root
