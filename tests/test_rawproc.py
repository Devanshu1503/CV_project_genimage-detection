import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torchvision")

from src.rawproc import raw_transforms  # noqa: E402


@pytest.mark.parametrize("size", [(128, 128), (500, 375), (512, 512), (100, 80)])
@pytest.mark.parametrize("train", [True, False])
def test_any_raw_size_gives_fixed_crop(size, train):
    img = Image.fromarray((np.random.default_rng(0).random((size[1], size[0], 3)) * 255).astype(np.uint8))
    x = raw_transforms(192, train)(img)
    assert tuple(x.shape) == (3, 192, 192)
