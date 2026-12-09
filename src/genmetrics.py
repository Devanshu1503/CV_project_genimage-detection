"""Problem 2 metrics: FID / KID (realism), CLIP score + zero-shot class accuracy (prompt match)."""
# Refs: FID (Heusel et al. 2017, arXiv 1706.08500), KID (Binkowski et al. 2018, arXiv 1801.01401),
# CLIPScore (Hessel et al. 2021, arXiv 2104.08718), CLIP zero-shot (Radford et al. 2021, arXiv 2103.00020)
# FID/KID via torchmetrics + torch-fidelity Inception weights
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_images(paths, size: int | None = None):
    """Paths -> float tensor (N,3,H,W) in [0,1]."""
    import torch
    out = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        if size:
            img = img.resize((size, size), Image.BICUBIC)
        out.append(torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0)
    return torch.stack(out)


def fid_kid(real_paths, fake_paths, device: str = "cuda", batch_size: int = 64, kid_subset: int = 100,
            kid_subsets: int = 100, seed: int = 42) -> dict:
    """FID and KID between two image sets (Inception-v3 pool features). Lower = closer to real."""
    import torch
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance
    torch.manual_seed(seed)
    n = min(len(real_paths), len(fake_paths))
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    kid = KernelInceptionDistance(feature=2048, subset_size=min(kid_subset, n), subsets=kid_subsets,
                                  normalize=True).to(device)
    for paths, real in [(list(real_paths), True), (list(fake_paths), False)]:
        for i in range(0, len(paths), batch_size):
            x = load_images(paths[i:i + batch_size]).to(device)
            fid.update(x, real=real)
            kid.update(x, real=real)
    km, ks = kid.compute()
    return {"fid": float(fid.compute()), "kid_x1000": float(km) * 1000, "kid_std_x1000": float(ks) * 1000,
            "n_real": len(real_paths), "n_fake": len(fake_paths)}


def load_clip(model_id: str = "openai/clip-vit-large-patch14", device: str = "cuda"):
    """Full CLIP (image + text towers)."""
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(model_id).to(device).eval()
    return model, CLIPProcessor.from_pretrained(model_id)


def clip_image_embeddings(model, processor, paths, device: str = "cuda", batch_size: int = 64) -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
            px = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
            # pooled CLS -> projection (same as get_image_features, works on every transformers version)
            e = model.visual_projection(model.vision_model(pixel_values=px).pooler_output)
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def clip_text_embeddings(model, processor, texts, device: str = "cuda", batch_size: int = 256) -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            tok = processor(text=list(texts[i:i + batch_size]), return_tensors="pt", padding=True, truncation=True)
            out_t = model.text_model(input_ids=tok["input_ids"].to(device), attention_mask=tok["attention_mask"].to(device))
            e = model.text_projection(out_t.pooler_output)  # pooled EOS token -> projection
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)


def clip_score(img_emb: np.ndarray, txt_emb: np.ndarray) -> np.ndarray:
    """CLIPScore per image: 100 * max(cos(image, its own prompt), 0)."""
    return 100.0 * np.clip((img_emb * txt_emb).sum(1), 0, None)


def zero_shot_hits(img_emb: np.ndarray, class_emb: np.ndarray, true_idx, ks=(1, 5)) -> dict:
    """Does CLIP, choosing among all 1000 ImageNet classes, recover the class we prompted for?"""
    sims = img_emb @ class_emb.T
    order = np.argsort(-sims, axis=1)
    true_idx = np.asarray(true_idx)
    out = {f"top{k}": (order[:, :k] == true_idx[:, None]).any(1) for k in ks}
    out["pred_idx"] = order[:, 0]
    return out


def bootstrap_mean(x, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05) -> dict:
    """Mean + percentile CI (for CLIP score, accuracies, detection rates)."""
    x = np.asarray(x, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))
    b = x[idx].mean(1)
    return {"mean": float(x.mean()), "lo": float(np.quantile(b, alpha / 2)), "hi": float(np.quantile(b, 1 - alpha / 2))}


def paired_bootstrap_diff(a, b, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05) -> dict:
    """mean(a) - mean(b) on the same prompts, resampled together."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(a), (n_boot, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    lo, hi = np.quantile(d, alpha / 2), np.quantile(d, 1 - alpha / 2)
    return {"diff": float(a.mean() - b.mean()), "lo": float(lo), "hi": float(hi), "significant": bool(lo > 0 or hi < 0)}


def image_paths(folder, stems, ext: str = ".jpg") -> list[Path]:
    return [Path(folder) / f"{s}{ext}" for s in stems]
