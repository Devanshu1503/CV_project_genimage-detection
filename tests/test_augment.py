import numpy as np
from PIL import Image

from src.augment import JpegIf, RandomDegrade


def _img(seed=0):
    return Image.fromarray((np.random.default_rng(seed).random((64, 64, 3)) * 255).astype(np.uint8))


def _same(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b))


def test_p_zero_changes_nothing_and_p_one_changes_pixels():
    img = _img()
    assert RandomDegrade(p=0.0)(img, "a") is img
    out = RandomDegrade(p=1.0)(img, "a")
    assert out.size == img.size and not _same(out, img)


def test_per_image_seed_is_deterministic():
    img = _img()
    f = RandomDegrade(per_image_seed=True)
    assert _same(f(img, "x"), f(img, "x"))
    # different ids get different damage for at least one of a few ids
    assert any(not _same(f(img, "x"), f(img, k)) for k in ["y", "z", "w"])


def test_only_ids_skips_other_images():
    img = _img()
    f = RandomDegrade(p=1.0, only_ids={"a"})
    assert f(img, "b") is img
    assert not _same(f(img, "a"), img)


def test_jpeg_if_only_touches_listed_ids():
    img = _img()
    f = JpegIf({"fake1"}, quality=50)
    assert f(img, "real1") is img
    out = f(img, "fake1")
    assert out.size == img.size and not _same(out, img)
