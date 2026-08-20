from __future__ import annotations

import torch
from torch import nn

from .config import SkeletonFutureConfig
from .model import ContinuousTimeEmbedding, SkeletonTransitionEncoder, TubeCropper


class GlobalContextBaseline(nn.Module):
    """Global exo X3D baseline, optionally with naive skeleton fusion."""

    def __init__(
        self,
        config: SkeletonFutureConfig,
        *,
        tube_encoder: nn.Module,
        use_skeleton: bool,
    ) -> None:
        super().__init__()
        self.config = config
        self.tube_encoder = tube_encoder
        self.use_skeleton = use_skeleton
        self.skeleton_encoder = (
            SkeletonTransitionEncoder(config) if use_skeleton else None
        )
        self.cropper = TubeCropper(config.crop_size, crop_fraction=1.0)
        self.horizon_embedding = ContinuousTimeEmbedding(config.skeleton_dim)
        input_dim = config.video_dim + config.skeleton_dim
        if use_skeleton:
            input_dim += config.skeleton_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, config.skeleton_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.skeleton_dim, config.num_classes),
        )

    def forward(
        self,
        exo_video: torch.Tensor,
        horizon: torch.Tensor,
        tracked_pose: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if exo_video.ndim != 5 or exo_video.shape[2] != 3:
            raise ValueError("exo_video must have shape [B, T, 3, H, W]")
        if exo_video.shape[1] < self.config.tube_frames:
            raise ValueError("exo_video does not contain enough tube frames")
        if not exo_video.is_floating_point() or not torch.isfinite(exo_video).all():
            raise ValueError("exo_video must contain finite floating point RGB")
        if ((exo_video < 0) | (exo_video > 1)).any():
            raise ValueError("exo_video must contain RGB in [0, 1]")
        horizon = horizon.reshape(-1).to(device=exo_video.device, dtype=exo_video.dtype)
        if horizon.shape[0] != exo_video.shape[0] or not torch.isfinite(horizon).all():
            raise ValueError("horizon must contain one finite value per sample")
        if (horizon <= 0).any():
            raise ValueError("horizon must be positive")

        indices = torch.linspace(
            0,
            exo_video.shape[1] - 1,
            self.config.tube_frames,
            device=exo_video.device,
        ).round().long()
        video = exo_video.index_select(1, indices)
        centers = torch.zeros(
            video.shape[0], video.shape[1], 2, device=video.device, dtype=video.dtype
        )
        video_features = self.tube_encoder(self.cropper(video, centers))
        if video_features.shape[-1] != self.config.video_dim:
            raise ValueError("tube encoder output does not match config.video_dim")
        features = [video_features]
        outputs: dict[str, torch.Tensor] = {"video_features": video_features}
        if self.skeleton_encoder is not None:
            if tracked_pose is None:
                raise ValueError("tracked_pose is required when use_skeleton=True")
            skeleton = self.skeleton_encoder(tracked_pose, horizon)
            features.append(skeleton["intention"])
            outputs["skeleton_logits"] = skeleton["skeleton_logits"]
        features.append(self.horizon_embedding(horizon))
        outputs["logits"] = self.classifier(torch.cat(features, dim=-1))
        return outputs
