"""Tiny image encoder.

A real SAM uses a large ViT to turn an image into a dense grid of feature
vectors (an image embedding). Pulling a multi hundred megabyte ViT into a unit
test is not practical, so this module is a small stand in convolutional encoder.
It plays exactly the same role in the architecture: it maps an image of shape
(B, C, H, W) to an embedding of shape (B, embed_dim, H // stride, W // stride).
Everything downstream (prompt encoder, mask decoder, finetune loop) is real and
treats this embedding the way it would treat a frozen pretrained one.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TinyImageEncoder(nn.Module):
    """Small CNN that produces a dense image embedding.

    The total spatial downsample factor is fixed at 4 (two stride 2 blocks),
    so an input of (B, in_chans, H, W) yields (B, embed_dim, H/4, W/4).
    """

    stride: int = 4

    def __init__(self, in_chans: int = 3, embed_dim: int = 64) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.net = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim // 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(1, embed_dim // 2),
            nn.GELU(),
            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(1, embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.dim() != 4:
            raise ValueError(f"expected (B, C, H, W), got shape {tuple(image.shape)}")
        return self.net(image)
