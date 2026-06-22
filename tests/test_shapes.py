"""Shape and behavior tests for the encoders, decoder, and full model."""

import torch

from src.image_encoder import TinyImageEncoder
from src.model import PromptableSegmenter
from src.prompt_encoder import LABEL_FOREGROUND, PromptEncoder


def test_image_encoder_downsamples():
    enc = TinyImageEncoder(in_chans=3, embed_dim=64)
    x = torch.randn(2, 3, 32, 48)
    out = enc(x)
    assert out.shape == (2, 64, 32 // enc.stride, 48 // enc.stride)


def test_prompt_encoder_point_shape():
    pe = PromptEncoder(embed_dim=64)
    points = torch.tensor([[[10.0, 12.0], [5.0, 7.0]]])  # (1, 2, 2)
    labels = torch.tensor([[1, 0]])  # (1, 2)
    emb = pe((32, 32), points=points, point_labels=labels)
    assert emb.shape == (1, 2, 64)


def test_prompt_encoder_box_shape():
    pe = PromptEncoder(embed_dim=64)
    boxes = torch.tensor([[4.0, 4.0, 20.0, 20.0]])  # (1, 4)
    emb = pe((32, 32), boxes=boxes)
    # A box becomes two corner tokens.
    assert emb.shape == (1, 2, 64)


def test_prompt_encoder_empty_returns_placeholder():
    pe = PromptEncoder(embed_dim=64)
    emb = pe((32, 32))
    assert emb.shape == (1, 1, 64)


def test_point_prompt_yields_mask_of_right_shape():
    model = PromptableSegmenter(embed_dim=64)
    image = torch.randn(3, 32, 32)
    mask = model.predict_from_point(image, point_xy=(16, 16))
    assert mask.shape == (1, 1, 32, 32)


def test_box_prompt_yields_mask_of_right_shape():
    model = PromptableSegmenter(embed_dim=64)
    image = torch.randn(3, 40, 40)
    mask = model.predict_from_box(image, box_xyxy=(5, 5, 30, 30))
    assert mask.shape == (1, 1, 40, 40)


def test_batched_forward_mask_shape():
    model = PromptableSegmenter(embed_dim=64)
    images = torch.randn(4, 3, 32, 32)
    points = torch.randint(0, 32, (4, 1, 2)).float()
    labels = torch.full((4, 1), LABEL_FOREGROUND, dtype=torch.long)
    mask = model(images, points=points, point_labels=labels)
    assert mask.shape == (4, 1, 32, 32)


def test_mask_is_finite():
    model = PromptableSegmenter(embed_dim=64)
    image = torch.randn(3, 32, 32)
    mask = model.predict_from_point(image, point_xy=(10, 20))
    assert torch.isfinite(mask).all()


def test_non_square_image_supported():
    model = PromptableSegmenter(embed_dim=64)
    image = torch.randn(3, 24, 40)
    mask = model.predict_from_box(image, box_xyxy=(2, 2, 20, 18))
    assert mask.shape == (1, 1, 24, 40)
