"""Problem 2: text-to-image generation with SDXL-Turbo and SD-Turbo."""
# Refs: Sauer et al. 2023, Adversarial Diffusion Distillation (SDXL-Turbo / SD-Turbo), arXiv 2311.17042
# diffusers: github.com/huggingface/diffusers
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd


def imagenet_class_names() -> list[str]:
    """1000 ImageNet class names in index order (ships with torchvision, no download)."""
    from torchvision.models import ResNet50_Weights
    return list(ResNet50_Weights.IMAGENET1K_V2.meta["categories"])


def make_prompt_plan(n: int, seed: int, template: str = "a photo of a {}") -> pd.DataFrame:
    """n distinct ImageNet classes, one prompt + one seed each. Both generators use the same plan."""
    names = imagenet_class_names()
    if n > len(names):
        raise ValueError(f"n={n} > {len(names)} classes")
    rng = np.random.default_rng(seed)
    cls = np.sort(rng.choice(len(names), n, replace=False))
    return pd.DataFrame({
        "gen_id": np.arange(n),
        "imagenet_idx": cls,
        "class_name": [names[c] for c in cls],
        "prompt": [template.format(names[c]) for c in cls],
        "seed": seed * 1000 + np.arange(n),
        "stem": [f"img_{i:04d}_{c:03d}" for i, c in enumerate(cls)],
    })


def load_pipeline(model_id: str, device: str = "cuda", fp16: bool = True):
    import torch
    from diffusers import AutoPipelineForText2Image
    kw = {"torch_dtype": torch.float16, "variant": "fp16"} if fp16 else {}
    pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kw).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _run(pipe, prompts, seeds, steps, guidance, size, device):
    import torch
    gens = [torch.Generator(device).manual_seed(int(s)) for s in seeds]
    return pipe(prompt=list(prompts), num_inference_steps=steps, guidance_scale=guidance,
                height=size, width=size, generator=gens).images


def generate_from_plan(pipe, plan: pd.DataFrame, out_dir, steps: int = 1, guidance: float = 0.0,
                       size: int = 512, batch_size: int = 4, device: str = "cuda") -> int:
    """Generate missing PNGs (resumable). One torch.Generator per image so seeds are exact."""
    from tqdm.auto import tqdm
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = plan.loc[[not (out_dir / f"{s}.png").exists() for s in plan["stem"]]]
    for i in tqdm(range(0, len(todo), batch_size), desc=str(out_dir.name)):
        b = todo.iloc[i:i + batch_size]
        for img, stem in zip(_run(pipe, b["prompt"], b["seed"], steps, guidance, size, device), b["stem"]):
            tmp = out_dir / f"{stem}.png.part"
            img.save(tmp, format="PNG")
            tmp.replace(out_dir / f"{stem}.png")
    return len(todo)


def speed_test(pipe, plan: pd.DataFrame, n: int = 20, steps: int = 1, guidance: float = 0.0,
               size: int = 512, device: str = "cuda") -> dict:
    """Seconds per image at batch 1 (after 2 warm-up images) + peak GPU memory."""
    import torch
    rows = plan.head(n + 2)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for k, (_, r) in enumerate(rows.iterrows()):
        t0 = time.perf_counter()
        _run(pipe, [r["prompt"]], [r["seed"]], steps, guidance, size, device)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        if k >= 2:  # skip warm-up
            times.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else float("nan")
    return {"sec_per_image": float(np.mean(times)), "sec_std": float(np.std(times)), "n_timed": len(times),
            "peak_gpu_gb": float(peak)}


def generation_metadata(model_id: str, steps: int, guidance: float, size: int, template: str, seed: int) -> dict:
    """Everything needed to redo the generation."""
    meta = {"model_id": model_id, "num_inference_steps": steps, "guidance_scale": guidance, "size": size,
            "prompt_template": template, "base_seed": seed, "python": platform.python_version()}
    for pkg in ["torch", "diffusers", "transformers"]:
        try:
            meta[f"{pkg}_version"] = __import__(pkg).__version__
        except ImportError:
            meta[f"{pkg}_version"] = None
    try:  # exact model commit
        from huggingface_hub import HfApi
        meta["model_revision"] = HfApi().model_info(model_id).sha
    except Exception as e:
        meta["model_revision"] = f"unknown ({type(e).__name__})"
    return meta


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
