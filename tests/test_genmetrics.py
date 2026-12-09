import numpy as np
import pytest
from PIL import Image

from src.genmetrics import bootstrap_mean, clip_score, paired_bootstrap_diff, zero_shot_hits


def _unit(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def test_clip_score_and_zero_shot():
    rng = np.random.default_rng(0)
    cls = _unit(rng.normal(size=(10, 16)))
    true = np.array([3, 7, 1])
    img = _unit(cls[true] + 0.01 * rng.normal(size=(3, 16)))
    s = clip_score(img, cls[true])
    assert s.shape == (3,) and (s > 95).all()
    h = zero_shot_hits(img, cls, true)
    assert h["top1"].all() and h["top5"].all() and (h["pred_idx"] == true).all()
    h2 = zero_shot_hits(img, cls, np.array([0, 0, 0]))
    assert not h2["top1"].any()
    assert (clip_score(img, -cls[true]) == 0).all()  # negative cosine clipped to 0


def test_bootstrap_helpers():
    x = np.r_[np.ones(60), np.zeros(40)]
    r = bootstrap_mean(x, n_boot=300)
    assert r["lo"] <= 0.6 <= r["hi"]
    d = paired_bootstrap_diff(x, x, n_boot=300)
    assert d["diff"] == 0 and not d["significant"]
    d2 = paired_bootstrap_diff(np.ones(100), np.zeros(100), n_boot=300)
    assert d2["significant"]


def test_fid_kid_runs(tmp_path):
    pytest.importorskip("torchmetrics")
    pytest.importorskip("torch_fidelity")
    from src.genmetrics import fid_kid
    rng = np.random.default_rng(0)
    paths = []
    for i in range(8):
        p = tmp_path / f"{i}.jpg"
        Image.fromarray((rng.random((64, 64, 3)) * 255).astype(np.uint8)).save(p)
        paths.append(p)
    try:
        r = fid_kid(paths[:4], paths[4:], device="cpu", batch_size=4, kid_subset=2, kid_subsets=5)
    except Exception as e:  # inception weights need a download
        pytest.skip(f"inception weights unavailable: {e}")
    assert set(r) >= {"fid", "kid_x1000", "kid_std_x1000"} and np.isfinite(r["fid"])
