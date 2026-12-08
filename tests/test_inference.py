import io

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.config import load_config  # noqa: E402
from src.image_utils import process_file  # noqa: E402
from src.inference import (PredictionLog, ProbeDetector, ResNetDetector, Service, preprocess_upload,  # noqa: E402
                           read_logs, verdict)


def _png_bytes(w=300, h=200, seed=0, mode="RGB"):
    a = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).convert(mode).save(buf, format="PNG")
    return buf.getvalue()


def test_preprocess_upload_matches_training(tmp_path):
    raw = _png_bytes()
    src = tmp_path / "x.png"
    src.write_bytes(raw)
    process_file(src, tmp_path / "x.jpg")
    train = np.asarray(Image.open(tmp_path / "x.jpg").convert("RGB"))
    serve = np.asarray(preprocess_upload(Image.open(io.BytesIO(raw))))
    assert serve.shape == (224, 224, 3) and np.array_equal(train, serve)


def test_verdict():
    assert verdict(0.9) == "fake" and verdict(0.1) == "real"
    assert verdict(0.55, 0.5, 0.1) == "uncertain" and verdict(0.65, 0.5, 0.1) == "fake"


def test_resnet_ckpt_roundtrip(tmp_path):
    from src.models import build_resnet50
    torch.manual_seed(0)
    m = build_resnet50(weights=None)
    torch.save({"model": m.state_dict(), "epoch": 3, "val_auroc": 0.9}, tmp_path / "best.pt")
    det = ResNetDetector(tmp_path / "best.pt", crop_size=64)
    img = preprocess_upload(Image.open(io.BytesIO(_png_bytes())), size=96)
    p = det.score([img, img])
    m.eval()
    with torch.no_grad():
        ref = torch.sigmoid(m(det.tf(img).unsqueeze(0))).item()
    assert p.shape == (2,) and abs(p[0] - ref) < 1e-5 and len(det.version) == 12
    heat, pc = det.explain(img)
    assert heat.shape == (64, 64, 3) and heat.dtype == np.uint8 and abs(pc - ref) < 1e-4


class _FakeExtractor(torch.nn.Module):
    def forward(self, x):
        return x.mean(dim=(2, 3))  # 3-d "features"


class _FakeClf:
    def predict_proba(self, z):
        p = 1 / (1 + np.exp(-z[:, 0]))
        return np.stack([1 - p, p], 1)


def test_service_logs_and_probe(tmp_path):
    cfg = load_config()
    probe = ProbeDetector("clip", None, cfg, extractor=_FakeExtractor(), clf=_FakeClf(), name="probe")
    rn = ResNetDetector(None, crop_size=192, name="resnet50_aug")
    svc = Service({"probe": probe, "resnet50_aug": rn}, cfg, PredictionLog(tmp_path / "logs"))
    for s in range(3):
        r = svc.predict(_png_bytes(seed=s, mode="L"), "probe", explain=True)
    assert 0 <= r["p_fake"] <= 1 and r["verdict"] in {"real", "fake", "uncertain"}
    assert r["input"]["format"] == "PNG" and r["processed"].size == (224, 224)
    assert r["gradcam_model"] == "resnet50_aug" and r["gradcam"].shape == (192, 192, 3)
    log = read_logs(tmp_path / "logs")
    assert len(log) == 3 and {"p_fake", "model_version", "latency_ms"} <= set(log.columns)
    assert "processed" not in log.columns and "gradcam" not in log.columns
