from __future__ import annotations

import torch


def bounded_interpolation_valid(valid: torch.Tensor, max_gap: int) -> torch.Tensor:
    """Keep observations and internal gaps no longer than ``max_gap`` frames."""

    if valid.ndim != 2 or valid.dtype != torch.bool:
        raise ValueError("valid must be a boolean [B, T] tensor")
    if max_gap < 0:
        raise ValueError("max_gap must be non-negative")
    steps = valid.shape[1]
    indices = torch.arange(steps, device=valid.device)[None].expand_as(valid)
    left = torch.cummax(torch.where(valid, indices, -1), dim=1).values
    right = torch.flip(
        torch.cummin(
            torch.flip(torch.where(valid, indices, steps), dims=(1,)), dim=1
        ).values,
        dims=(1,),
    )
    internal = (left >= 0) & (right < steps)
    short_gap = right - left - 1 <= max_gap
    return valid | (internal & short_gap)


def interpolate_missing(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Linearly fill temporal gaps and hold the nearest valid endpoint."""

    if values.ndim != 3 or valid.shape != values.shape[:2]:
        raise ValueError("values must be [B, T, C] and valid must be [B, T]")
    if not valid.any(dim=1).all():
        raise ValueError("Each trajectory needs at least one valid frame")
    steps = values.shape[1]
    indices = torch.arange(steps, device=values.device)[None].expand_as(valid)
    left = torch.cummax(torch.where(valid, indices, -1), dim=1).values
    right = torch.flip(
        torch.cummin(
            torch.flip(torch.where(valid, indices, steps), dims=(1,)), dim=1
        ).values,
        dims=(1,),
    )
    left = torch.where(left < 0, right, left)
    right = torch.where(right >= steps, left, right)
    left_value = values.gather(1, left[..., None].expand_as(values))
    right_value = values.gather(1, right[..., None].expand_as(values))
    weight = (indices - left).to(values.dtype) / (right - left).clamp_min(1)
    return left_value + weight[..., None] * (right_value - left_value)
