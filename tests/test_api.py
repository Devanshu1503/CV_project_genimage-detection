import io
import os

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("python_multipart")  # fastapi form uploads


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ.update(GENIMAGE_PROJECT_ROOT=str(tmp_path_factory.mktemp("proj")), GENIMAGE_ALLOW_UNTRAINED="1",
                      GENIMAGE_NO_LOG="1", GENIMAGE_DEVICE="cpu", GENIMAGE_MODELS="resnet50,clip")
    from fastapi.testclient import TestClient
    import app.api as api
    api.hub.load_all()  # make sure the background load is done
    return TestClient(api.app)


def _jpg():
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (300, 400, 3), dtype=np.uint8)).save(buf, "JPEG", quality=80)
    return buf.getvalue()


def test_lab_endpoints(client):
    assert client.get("/").status_code == 200
    ms = client.get("/api/models").json()
    st = {m["name"]: m["status"] for m in ms["models"]}
    assert st["resnet50"] == "stand-in" and st["clip"] == "stand-in" and st["dinov2"] == "not configured"
    f = {"file": ("x.jpg", _jpg(), "image/jpeg")}
    r = client.post("/api/analyze", files=f, data={"models": "resnet50,clip", "steps": '[["blur", 1]]'}).json()
    assert len(r["results"]) == 2 and "resnet50" in r["cams"] and r["model_input"].startswith("data:image/jpeg")
    s = client.post("/api/stress", files=f, data={"models": "clip", "family": "noise"}).json()
    assert len(s["scores"]["clip"]) == len(s["levels"])
    assert client.post("/api/analyze", files=f, data={"models": "dinov2"}).status_code == 409
    assert {m["name"]: m["problem"] for m in ms["models"]}["clip_aug"] == "1b"
    assert client.post("/api/analyze", files={"file": ("x.txt", b"hi", "text/plain")}).status_code == 415
    assert client.get("/api/samples").json() == []  # no manifests in the temp project
    assert client.get("/api/sample", params={"id": "ADM/val/ai/x.PNG", "kind": "thumb"}).status_code == 404
    p = client.post("/predict?model=resnet50&explain=true", files=f).json()
    assert 0 <= p["p_fake"] <= 1 and "gradcam_png_base64" in p
    assert p["latency_total_ms"] >= p["latency_ms"] and len(p["config_sha"]) == 12


def test_validation_and_readiness(client):
    f = {"file": ("x.jpg", _jpg(), "image/jpeg")}
    bad = [('[["resize", 1000]]', 400), ('[["rotate", 1]]', 400), ("not json", 400), ('[["jpeg", 50]]', 200)]
    for steps, code in bad:
        assert client.post("/api/analyze", files=f, data={"models": "resnet50", "steps": steps}).status_code == code, steps
    assert client.post("/api/analyze", files=f, data={"models": "resnet50", "threshold": "2"}).status_code == 422
    # the deployed model (clip_aug) is not loaded in this test server: not ready, and no silent fallback
    h = client.get("/health")
    assert h.status_code == 503 and h.json()["ready"] is False
    assert client.post("/predict", files=f).status_code == 503
    assert client.post("/predict?model=nope", files=f).status_code == 404
    assert client.post("/predict?model=resnet50", files={"file": ("x.txt", b"hi", "text/plain")}).status_code == 415
