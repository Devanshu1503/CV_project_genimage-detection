"""Random training damage for Problem 2b (resize / blur / JPEG), moved out of notebook 08."""
# Refs: Wang et al. 2020, arXiv 1912.11035
from __future__ import annotations

import random

from .degrade import blur, jpeg, resize_roundtrip, stable_seed


class RandomDegrade:
    """Random resize / blur / JPEG, each applied with prob p (idea from Wang et al. 2020, arXiv 1912.11035)."""

    def __init__(self, p=0.5, jpeg_q=(60, 100), scale=(0.5, 1.5), sigma=(0.1, 2.0), only_ids=None, per_image_seed=False):
        self.p, self.jpeg_q, self.scale, self.sigma = p, jpeg_q, scale, sigma
        self.only_ids = only_ids              # None = damage every image, else only these sample_ids
        self.per_image_seed = per_image_seed  # True = same damage for the same image every time (needed for cached features)

    def __call__(self, img, sample_id=""):
        if self.only_ids is not None and sample_id not in self.only_ids:
            return img
        rng = random.Random(stable_seed("aug", sample_id) if self.per_image_seed else None)
        if rng.random() < self.p:
            img = resize_roundtrip(img, rng.uniform(*self.scale))
        if rng.random() < self.p:
            img = blur(img, rng.uniform(*self.sigma))
        if rng.random() < self.p:
            img = jpeg(img, rng.randint(*self.jpeg_q))
        return img


class JpegIf:
    """JPEG-save only the listed sample_ids (e.g. only the fakes), keeps the size. Used in notebook 05."""

    def __init__(self, ids, quality: int = 96):
        self.ids, self.quality = set(ids), quality

    def __call__(self, img, sample_id=""):
        return jpeg(img, self.quality) if sample_id in self.ids else img
