"""Deterministic image rotations for rotation-prediction SSL."""

from __future__ import annotations

import torch


def rotate_all_quarter_turns(
    images: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return every quarter-turn rotation of each image and its target.

    Images remain grouped by source image: all four rotations of image zero
    precede all four rotations of image one.
    """
    if images.ndim != 4:
        raise ValueError("images must have shape [B, C, H, W].")
    if images.shape[0] == 0:
        raise ValueError("images must contain a non-empty batch.")
    if images.shape[-2] != images.shape[-1]:
        raise ValueError("images must have square spatial dimensions.")

    rotations = torch.stack(
        [torch.rot90(images, k=turns, dims=(-2, -1)) for turns in range(4)],
        dim=1,
    )
    rotated_images = rotations.reshape(
        -1,
        images.shape[1],
        images.shape[2],
        images.shape[3],
    )
    rotation_targets = torch.arange(
        4,
        dtype=torch.long,
        device=images.device,
    ).repeat(images.shape[0])

    return rotated_images, rotation_targets
