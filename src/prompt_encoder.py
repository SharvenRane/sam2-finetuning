"""Prompt encoder.

Turns user prompts (points and boxes) into a set of sparse embeddings that the
mask decoder can attend to. This mirrors SAM's design:

  * Each point is encoded by a random Fourier positional embedding of its
    (x, y) coordinate, plus a learned embedding for its label (foreground,
    background, or a box corner).
  * A box is encoded as its two corners, top left labelled as one corner type
    and bottom right as the other.

The positional embedding is the standard "random spatial frequencies" scheme:
project normalized coordinates through a fixed Gaussian matrix, then take sin
and cos. Coordinates are normalized to [0, 1] using the original image size so
the encoding is resolution independent.
"""

from __future__ import annotations

import torch
import torch.nn as nn


# Label ids used internally for sparse prompt tokens.
LABEL_BACKGROUND = 0
LABEL_FOREGROUND = 1
LABEL_BOX_TOP_LEFT = 2
LABEL_BOX_BOTTOM_RIGHT = 3
_NUM_LABELS = 4


class PositionEmbeddingRandom(nn.Module):
    """Random Fourier feature positional embedding for 2D coordinates."""

    def __init__(self, num_pos_feats: int = 32, scale: float = 1.0) -> None:
        super().__init__()
        # Fixed (non learned) Gaussian projection, registered as a buffer so it
        # moves with the module and is reproducible given a manual seed.
        self.register_buffer(
            "gaussian_matrix", scale * torch.randn(2, num_pos_feats)
        )

    def forward_coords(self, coords: torch.Tensor) -> torch.Tensor:
        """Embed coordinates already normalized to [0, 1].

        coords: (..., 2) -> output (..., 2 * num_pos_feats)
        """
        coords = 2.0 * coords - 1.0  # map [0,1] -> [-1,1]
        coords = coords @ self.gaussian_matrix  # (..., num_pos_feats)
        coords = 2.0 * torch.pi * coords
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)


class PromptEncoder(nn.Module):
    """Encodes point and box prompts into sparse embeddings.

    embed_dim must match the image embedding channel dimension so the decoder
    can mix prompt tokens and image features in the same space.
    """

    def __init__(self, embed_dim: int = 64) -> None:
        super().__init__()
        if embed_dim % 2 != 0:
            raise ValueError("embed_dim must be even")
        self.embed_dim = embed_dim
        self.pe = PositionEmbeddingRandom(num_pos_feats=embed_dim // 2)
        self.label_embeddings = nn.Embedding(_NUM_LABELS, embed_dim)
        # A learned "no prompt" token returned when nothing is supplied, so the
        # decoder always receives at least one sparse token.
        self.not_a_point = nn.Parameter(torch.randn(embed_dim))

    def _encode_points(
        self,
        points: torch.Tensor,
        labels: torch.Tensor,
        image_size: tuple[int, int],
    ) -> torch.Tensor:
        """points: (B, N, 2) in pixel xy, labels: (B, N). Returns (B, N, embed_dim)."""
        h, w = image_size
        norm = points.clone().float()
        norm[..., 0] = norm[..., 0] / float(w)
        norm[..., 1] = norm[..., 1] / float(h)
        pos = self.pe.forward_coords(norm)  # (B, N, embed_dim)
        return pos + self.label_embeddings(labels)

    def forward(
        self,
        image_size: tuple[int, int],
        points: torch.Tensor | None = None,
        point_labels: torch.Tensor | None = None,
        boxes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build sparse prompt embeddings.

        Args:
            image_size: (H, W) of the original input image, for normalization.
            points: (B, N, 2) point coordinates in pixel xy, or None.
            point_labels: (B, N) labels (0 background, 1 foreground), or None.
            boxes: (B, 4) boxes as (x0, y0, x1, y1) in pixels, or None.

        Returns:
            (B, T, embed_dim) sparse embeddings, T >= 1.
        """
        batch = self._infer_batch(points, boxes)
        tokens: list[torch.Tensor] = []

        if points is not None:
            if point_labels is None:
                raise ValueError("point_labels required when points are given")
            tokens.append(self._encode_points(points, point_labels, image_size))

        if boxes is not None:
            if boxes.dim() != 2 or boxes.shape[-1] != 4:
                raise ValueError(f"boxes must be (B, 4), got {tuple(boxes.shape)}")
            corners = boxes.view(-1, 2, 2)  # (B, 2, 2): top-left, bottom-right
            corner_labels = torch.tensor(
                [LABEL_BOX_TOP_LEFT, LABEL_BOX_BOTTOM_RIGHT],
                device=boxes.device,
            ).unsqueeze(0).expand(corners.shape[0], -1)
            tokens.append(
                self._encode_points(corners, corner_labels, image_size)
            )

        if not tokens:
            # Nothing supplied: return the learned placeholder token.
            return self.not_a_point.view(1, 1, -1).expand(batch, 1, -1)

        return torch.cat(tokens, dim=1)

    @staticmethod
    def _infer_batch(
        points: torch.Tensor | None, boxes: torch.Tensor | None
    ) -> int:
        if points is not None:
            return points.shape[0]
        if boxes is not None:
            return boxes.shape[0]
        return 1
