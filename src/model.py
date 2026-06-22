"""Promptable segmentation model that ties the three pieces together."""

from __future__ import annotations

import torch
import torch.nn as nn

from .image_encoder import TinyImageEncoder
from .mask_decoder import MaskDecoder
from .prompt_encoder import LABEL_FOREGROUND, PromptEncoder


class PromptableSegmenter(nn.Module):
    """SAM style model: image encoder, prompt encoder, mask decoder."""

    def __init__(self, in_chans: int = 3, embed_dim: int = 64) -> None:
        super().__init__()
        self.image_encoder = TinyImageEncoder(in_chans=in_chans, embed_dim=embed_dim)
        self.prompt_encoder = PromptEncoder(embed_dim=embed_dim)
        self.mask_decoder = MaskDecoder(embed_dim=embed_dim)
        self.embed_dim = embed_dim

    def forward(
        self,
        image: torch.Tensor,
        points: torch.Tensor | None = None,
        point_labels: torch.Tensor | None = None,
        boxes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return mask logits of shape (B, 1, H, W) at the input resolution."""
        h, w = image.shape[-2], image.shape[-1]
        embedding = self.image_encoder(image)
        sparse = self.prompt_encoder(
            image_size=(h, w),
            points=points,
            point_labels=point_labels,
            boxes=boxes,
        )
        return self.mask_decoder(embedding, sparse, output_size=(h, w))

    def predict_from_point(
        self, image: torch.Tensor, point_xy: tuple[int, int]
    ) -> torch.Tensor:
        """Convenience: a single foreground point prompt for a single image."""
        if image.dim() == 3:
            image = image.unsqueeze(0)
        pts = torch.tensor([[[point_xy[0], point_xy[1]]]], dtype=torch.float32)
        labels = torch.tensor([[LABEL_FOREGROUND]], dtype=torch.long)
        return self.forward(image, points=pts, point_labels=labels)

    def predict_from_box(
        self, image: torch.Tensor, box_xyxy: tuple[int, int, int, int]
    ) -> torch.Tensor:
        """Convenience: a single box prompt for a single image."""
        if image.dim() == 3:
            image = image.unsqueeze(0)
        box = torch.tensor([list(box_xyxy)], dtype=torch.float32)
        return self.forward(image, boxes=box)
