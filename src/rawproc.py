"""Raw vs processed training helpers (notebook 05)."""
# Refs: Grommelt et al. 2024, arXiv 2403.17608; Wang et al. 2020, arXiv 1912.11035
from __future__ import annotations

from . import datasets as ds


def raw_transforms(crop_size: int, train: bool):
    """Raw files come in many sizes. Train: random crop (pad small images) + flip. Eval: center crop (pads small ones). No resize."""
    from torchvision import transforms as T
    if train:
        aug = [T.RandomCrop(crop_size, pad_if_needed=True), T.RandomHorizontalFlip()]
    else:
        aug = [T.CenterCrop(crop_size)]
    return T.Compose(aug + [T.ToTensor(), T.Normalize(ds.IMAGENET_MEAN, ds.IMAGENET_STD)])
