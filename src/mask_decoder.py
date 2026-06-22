"""Mask decoder.

Given an image embedding and a set of sparse prompt tokens, predict a mask at
the resolution of the original image. This is a lightweight but real version of
SAM's two way transformer decoder:

  * A learned mask token is prepended to the prompt tokens.
  * A small transformer lets the tokens attend to each other and to the
    flattened image features (and the image features attend back), so prompt
    information is mixed into the spatial map.
  * The updated mask token produces a dynamic 1x1 filter that is applied to the
    transformed image features to give a low resolution mask, which is then
    upsampled to the input resolution.

The output is a single mask logit map of shape (B, 1, H, W).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoWayAttentionBlock(nn.Module):
    """One block where tokens attend to image features and back."""

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: int = 2) -> None:
        super().__init__()
        self.token_self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.token_to_image = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )
        self.norm3 = nn.LayerNorm(dim)
        self.image_to_token = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm4 = nn.LayerNorm(dim)

    def forward(
        self, tokens: torch.Tensor, image: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # tokens: (B, T, D), image: (B, HW, D)
        attn, _ = self.token_self_attn(tokens, tokens, tokens)
        tokens = self.norm1(tokens + attn)

        attn, _ = self.token_to_image(tokens, image, image)
        tokens = self.norm2(tokens + attn)

        tokens = self.norm3(tokens + self.mlp(tokens))

        attn, _ = self.image_to_token(image, tokens, tokens)
        image = self.norm4(image + attn)
        return tokens, image


class MaskDecoder(nn.Module):
    """Predicts a mask from an image embedding and sparse prompt tokens."""

    def __init__(self, embed_dim: int = 64, num_blocks: int = 2, num_heads: int = 4) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.mask_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.blocks = nn.ModuleList(
            [TwoWayAttentionBlock(embed_dim, num_heads) for _ in range(num_blocks)]
        )
        # Learned dense positional embedding added to image features, sized
        # lazily per spatial resolution and cached.
        self._pos_cache: dict[tuple[int, int], torch.Tensor] = {}
        self.pos_proj = nn.Linear(2, embed_dim)
        # Turns the updated mask token into a dynamic filter.
        self.filter_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        # Refines image features before applying the dynamic filter.
        self.feature_proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)

    def _dense_pos(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        ys = torch.linspace(0, 1, h, device=device)
        xs = torch.linspace(0, 1, w, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([grid_x, grid_y], dim=-1).view(h * w, 2)
        return self.pos_proj(coords)  # (HW, D)

    def forward(
        self,
        image_embedding: torch.Tensor,
        sparse_prompt: torch.Tensor,
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        """Return mask logits of shape (B, 1, output_size[0], output_size[1])."""
        b, d, h, w = image_embedding.shape
        if d != self.embed_dim:
            raise ValueError(
                f"image embedding channels {d} != embed_dim {self.embed_dim}"
            )
        image = image_embedding.flatten(2).permute(0, 2, 1)  # (B, HW, D)
        pos = self._dense_pos(h, w, image.device).unsqueeze(0)  # (1, HW, D)
        image = image + pos

        mask_tok = self.mask_token.expand(b, -1, -1)  # (B, 1, D)
        tokens = torch.cat([mask_tok, sparse_prompt], dim=1)  # (B, 1+T, D)

        for block in self.blocks:
            tokens, image = block(tokens, image)

        # Dynamic filter from the (updated) mask token.
        filt = self.filter_mlp(tokens[:, 0, :])  # (B, D)

        feat = image.permute(0, 2, 1).view(b, d, h, w)
        feat = self.feature_proj(feat)  # (B, D, h, w)

        # Apply per sample 1x1 dynamic filter: dot product over channels.
        low_res = torch.einsum("bchw,bc->bhw", feat, filt).unsqueeze(1)  # (B,1,h,w)

        mask = F.interpolate(
            low_res, size=output_size, mode="bilinear", align_corners=False
        )
        return mask
