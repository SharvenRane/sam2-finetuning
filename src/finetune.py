"""Finetune loop.

Trains a PromptableSegmenter on a fixed synthetic batch using point prompts and
Dice loss. Returns the loss history so callers (and tests) can confirm that the
Dice loss actually decreases.
"""

from __future__ import annotations

from typing import Callable

import torch

from .losses import dice_loss
from .model import PromptableSegmenter
from .synthetic_data import make_batch


def finetune(
    model: PromptableSegmenter,
    batch: dict[str, torch.Tensor],
    steps: int = 60,
    lr: float = 1e-3,
    prompt: str = "point",
    on_step: Callable[[int, float], None] | None = None,
) -> list[float]:
    """Run a short finetune and return the per step Dice loss.

    Args:
        model: the segmenter to train.
        batch: output of make_batch (images, masks, points, point_labels, boxes).
        steps: number of optimizer steps.
        lr: learning rate.
        prompt: "point" or "box", which prompt type to train on.
        on_step: optional callback(step, loss).

    Returns:
        List of Dice loss values, one per step.
    """
    if prompt not in ("point", "box"):
        raise ValueError("prompt must be 'point' or 'box'")

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history: list[float] = []
    model.train()

    images = batch["images"]
    masks = batch["masks"]

    for step in range(steps):
        opt.zero_grad()
        if prompt == "point":
            logits = model(
                images,
                points=batch["points"],
                point_labels=batch["point_labels"],
            )
        else:
            logits = model(images, boxes=batch["boxes"])
        loss = dice_loss(logits, masks)
        loss.backward()
        opt.step()
        val = float(loss.detach())
        history.append(val)
        if on_step is not None:
            on_step(step, val)
    return history


def train_demo(steps: int = 80, seed: int = 0) -> list[float]:
    """Self contained demo: build a model and finetune on a synthetic batch."""
    torch.manual_seed(seed)
    model = PromptableSegmenter()
    batch = make_batch(n=8, size=32, seed=seed)
    return finetune(model, batch, steps=steps)
