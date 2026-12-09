import pytest

pytest.importorskip("torchvision")

from src.generate import make_prompt_plan  # noqa: E402


def test_prompt_plan():
    plan = make_prompt_plan(50, seed=42)
    assert len(plan) == 50 and plan["imagenet_idx"].is_unique and plan["seed"].is_unique and plan["stem"].is_unique
    assert plan["prompt"].str.startswith("a photo of a ").all()
    assert plan.equals(make_prompt_plan(50, seed=42))  # reproducible
