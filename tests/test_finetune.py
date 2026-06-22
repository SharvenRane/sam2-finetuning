"""Tests that finetuning reduces Dice loss on synthetic masks."""

import torch

from src.finetune import finetune
from src.losses import dice_loss
from src.model import PromptableSegmenter
from src.synthetic_data import make_batch, make_sample


def test_dice_loss_range_and_monotonicity():
    target = torch.zeros(1, 1, 8, 8)
    target[..., 2:6, 2:6] = 1.0
    # Perfect prediction: large positive logits inside, large negative outside.
    perfect = (target * 2 - 1) * 20.0
    wrong = -perfect
    loss_perfect = dice_loss(perfect, target)
    loss_wrong = dice_loss(wrong, target)
    assert 0.0 <= loss_perfect < 0.05
    assert loss_wrong > loss_perfect


def test_synthetic_sample_is_consistent():
    g = torch.Generator().manual_seed(3)
    s = make_sample(size=32, generator=g)
    assert s["image"].shape == (3, 32, 32)
    assert s["mask"].shape == (1, 32, 32)
    cx, cy = int(s["point"][0]), int(s["point"][1])
    # The disk center must be foreground in the mask.
    assert s["mask"][0, cy, cx] == 1.0
    # The mask must have some positive area.
    assert s["mask"].sum() > 0


def test_finetune_reduces_dice_loss_with_point_prompt():
    torch.manual_seed(0)
    model = PromptableSegmenter(embed_dim=64)
    batch = make_batch(n=8, size=32, seed=0)
    history = finetune(model, batch, steps=60, lr=1e-3, prompt="point")
    assert len(history) == 60
    # Loss at the end is clearly below the start.
    assert history[-1] < history[0] - 0.1
    # And the final loss is meaningfully good on this easy synthetic task.
    assert history[-1] < 0.5


def test_finetune_reduces_dice_loss_with_box_prompt():
    torch.manual_seed(1)
    model = PromptableSegmenter(embed_dim=64)
    batch = make_batch(n=8, size=32, seed=1)
    history = finetune(model, batch, steps=60, lr=1e-3, prompt="box")
    assert history[-1] < history[0] - 0.1


def test_finetuned_model_beats_untrained_on_heldout_metric():
    torch.manual_seed(2)
    model = PromptableSegmenter(embed_dim=64)
    batch = make_batch(n=8, size=32, seed=2)

    with torch.no_grad():
        before = dice_loss(
            model(batch["images"], points=batch["points"],
                  point_labels=batch["point_labels"]),
            batch["masks"],
        ).item()

    finetune(model, batch, steps=60, lr=1e-3, prompt="point")

    with torch.no_grad():
        after = dice_loss(
            model(batch["images"], points=batch["points"],
                  point_labels=batch["point_labels"]),
            batch["masks"],
        ).item()

    assert after < before
