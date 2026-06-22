"""Synthetic promptable segmentation data.

Generates images that contain a single bright disk on a darker background. The
ground truth mask is the disk. The natural prompt is a point at the disk center
or a box around the disk. This gives a clean, fully offline dataset where a
correct model should learn to turn a prompt into the matching mask.
"""

from __future__ import annotations

import torch


def make_sample(
    size: int = 32,
    radius_range: tuple[int, int] = (5, 9),
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Create one (image, mask, point, box) sample.

    Returns a dict with:
        image: (3, size, size) float tensor.
        mask:  (1, size, size) float tensor in {0, 1}.
        point: (2,) center xy of the disk.
        box:   (4,) xyxy bounding box of the disk.
    """
    g = generator
    lo, hi = radius_range
    if hi >= size // 2:
        hi = size // 2 - 1
    radius = int(torch.randint(lo, hi + 1, (1,), generator=g).item())
    cx = int(torch.randint(radius, size - radius, (1,), generator=g).item())
    cy = int(torch.randint(radius, size - radius, (1,), generator=g).item())

    ys = torch.arange(size).view(size, 1)
    xs = torch.arange(size).view(1, size)
    dist2 = (xs - cx) ** 2 + (ys - cy) ** 2
    mask = (dist2 <= radius**2).float()  # (size, size)

    bg = 0.2 * torch.rand(3, size, size, generator=g)
    fg = mask.unsqueeze(0)  # (1, size, size)
    image = bg + 0.8 * fg  # disk is bright in all channels

    point = torch.tensor([cx, cy], dtype=torch.float32)
    box = torch.tensor(
        [cx - radius, cy - radius, cx + radius, cy + radius], dtype=torch.float32
    )
    return {
        "image": image,
        "mask": mask.unsqueeze(0),
        "point": point,
        "box": box,
    }


def make_batch(
    n: int = 8, size: int = 32, seed: int = 0
) -> dict[str, torch.Tensor]:
    """Stack n samples into batched tensors with point prompts."""
    g = torch.Generator().manual_seed(seed)
    samples = [make_sample(size=size, generator=g) for _ in range(n)]
    images = torch.stack([s["image"] for s in samples])
    masks = torch.stack([s["mask"] for s in samples])
    points = torch.stack([s["point"] for s in samples]).unsqueeze(1)  # (n, 1, 2)
    point_labels = torch.ones(n, 1, dtype=torch.long)
    boxes = torch.stack([s["box"] for s in samples])  # (n, 4)
    return {
        "images": images,
        "masks": masks,
        "points": points,
        "point_labels": point_labels,
        "boxes": boxes,
    }
