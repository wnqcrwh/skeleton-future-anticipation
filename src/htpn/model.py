from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from .config import HTPNConfig, TemporalScale
from .parts import PartDefinition, ntu25_parts, part_pool_matrix


class ContinuousTimeEmbedding(nn.Module):
    """Fourier embedding for horizons and slice-relative times measured in seconds."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 2:
            raise ValueError("dim must be even for the Fourier embedding")
        frequencies = torch.logspace(0, 2, dim // 2)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.projection = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        angles = values.unsqueeze(-1) * self.frequencies * math.pi
        features = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return self.projection(features)


class HTPN(nn.Module):
    """Horizon-conditioned transition-aware part network.

    Inputs:
        skeleton: float tensor [batch, time, joints, coordinates]
        horizon: float tensor [batch] measured in seconds

    Outputs include logits and interpretable attention over scale/slice/part tokens.
    """

    def __init__(
        self,
        config: HTPNConfig,
        parts: tuple[PartDefinition, ...] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.parts = parts or ntu25_parts()
        self.num_parts = len(self.parts)
        self.register_buffer(
            "part_pool", part_pool_matrix(self.parts, config.num_joints), persistent=True
        )

        self.input_projection = nn.Sequential(
            nn.Linear(2 * config.in_channels, config.dim),
            nn.LayerNorm(config.dim),
            nn.GELU(),
        )
        self.joint_embedding = nn.Parameter(torch.randn(config.num_joints, config.dim) * 0.02)
        self.part_embedding = nn.Parameter(torch.randn(self.num_parts, config.dim) * 0.02)
        self.scale_embedding = nn.Parameter(torch.randn(len(config.scales), config.dim) * 0.02)

        self.slice_projection = nn.Sequential(
            nn.Linear(2 * config.dim, config.dim), nn.LayerNorm(config.dim), nn.GELU()
        )
        self.transition_projection = nn.Sequential(
            nn.Linear(3 * config.dim, config.dim),
            nn.LayerNorm(config.dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.time_embedding = ContinuousTimeEmbedding(config.dim)
        self.horizon_embedding = ContinuousTimeEmbedding(config.dim)

        layer = nn.TransformerEncoderLayer(
            d_model=config.dim,
            nhead=config.num_heads,
            dim_feedforward=config.mlp_ratio * config.dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.part_time_encoder = nn.TransformerEncoder(layer, config.num_layers)
        self.transition_head = nn.Linear(config.dim, 1)
        self.scale_gate = nn.Linear(config.dim, len(config.scales))
        self.classifier = nn.Sequential(
            nn.LayerNorm(config.dim),
            nn.Linear(config.dim, config.dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.dim, config.num_classes),
        )

    def _joint_part_features(self, skeleton: torch.Tensor) -> torch.Tensor:
        root = skeleton[:, :, self.config.root_joint : self.config.root_joint + 1]
        coordinates = skeleton - root
        velocity = torch.zeros_like(coordinates)
        velocity[:, 1:] = coordinates[:, 1:] - coordinates[:, :-1]
        joint_features = self.input_projection(torch.cat((coordinates, velocity), dim=-1))
        joint_features = joint_features + self.joint_embedding[None, None]
        part_features = torch.einsum("pv,btvd->btpd", self.part_pool, joint_features)
        return part_features + self.part_embedding[None, None]

    def _slice_scale(
        self, part_features: torch.Tensor, scale: TemporalScale, scale_index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        history = part_features[:, -scale.history_frames :]
        batch, _, parts, dim = history.shape
        chunks = history.reshape(batch, scale.num_slices, scale.slice_frames, parts, dim)
        mean_features = chunks.mean(dim=2)
        max_features = chunks.amax(dim=2)
        state = self.slice_projection(torch.cat((mean_features, max_features), dim=-1))

        first_difference = torch.zeros_like(state)
        first_difference[:, 1:] = state[:, 1:] - state[:, :-1]
        second_difference = torch.zeros_like(state)
        second_difference[:, 2:] = (
            first_difference[:, 2:] - first_difference[:, 1:-1]
        )
        transitions = self.transition_projection(
            torch.cat((state, first_difference, second_difference), dim=-1)
        )

        # Negative values denote seconds before the final observed frame.
        centers = -(
            torch.arange(scale.num_slices - 1, -1, -1, device=history.device, dtype=history.dtype)
            * scale.slice_frames
            + (scale.slice_frames - 1) / 2
        ) / self.config.fps
        transitions = transitions + self.time_embedding(centers)[None, :, None]
        transitions = transitions + self.scale_embedding[scale_index][None, None, None]

        scale_ids = torch.full(
            (scale.num_slices * self.num_parts,),
            scale_index,
            device=history.device,
            dtype=torch.long,
        )
        part_ids = torch.arange(self.num_parts, device=history.device).repeat(scale.num_slices)
        return transitions.flatten(1, 2), scale_ids, part_ids

    def forward(self, skeleton: torch.Tensor, horizon: torch.Tensor) -> dict[str, Any]:
        if skeleton.ndim != 4:
            raise ValueError("skeleton must have shape [B, T, V, C]")
        if skeleton.shape[1] < self.config.observation_frames:
            raise ValueError(
                f"Expected at least {self.config.observation_frames} frames, "
                f"received {skeleton.shape[1]}"
            )
        if skeleton.shape[2:] != (self.config.num_joints, self.config.in_channels):
            raise ValueError(
                "Joint/coordinate dimensions do not match config: "
                f"received {tuple(skeleton.shape[2:])}"
            )
        horizon = horizon.reshape(-1).to(device=skeleton.device, dtype=skeleton.dtype)
        if horizon.shape[0] != skeleton.shape[0]:
            raise ValueError("horizon must contain one value per batch item")

        part_features = self._joint_part_features(skeleton)
        token_groups: list[torch.Tensor] = []
        scale_groups: list[torch.Tensor] = []
        part_groups: list[torch.Tensor] = []
        for scale_index, scale in enumerate(self.config.scales):
            tokens, scale_ids, part_ids = self._slice_scale(part_features, scale, scale_index)
            token_groups.append(tokens)
            scale_groups.append(scale_ids)
            part_groups.append(part_ids)

        tokens = torch.cat(token_groups, dim=1)
        scale_ids = torch.cat(scale_groups)
        part_ids = torch.cat(part_groups)
        encoded = self.part_time_encoder(tokens)

        horizon_query = self.horizon_embedding(horizon)
        transition_logits = self.transition_head(encoded).squeeze(-1)
        selection_logits = torch.einsum("bd,bnd->bn", horizon_query, encoded) / math.sqrt(
            self.config.dim
        )
        selection_logits = selection_logits + transition_logits

        scale_representations: list[torch.Tensor] = []
        scale_attention: list[torch.Tensor] = []
        for scale_index in range(len(self.config.scales)):
            mask = scale_ids == scale_index
            attention = selection_logits[:, mask].softmax(dim=-1)
            representation = torch.einsum("bn,bnd->bd", attention, encoded[:, mask])
            scale_representations.append(representation)
            scale_attention.append(attention)

        stacked_scales = torch.stack(scale_representations, dim=1)
        scale_weights = self.scale_gate(horizon_query).softmax(dim=-1)
        representation = torch.einsum("bs,bsd->bd", scale_weights, stacked_scales)
        logits = self.classifier(representation)

        return {
            "logits": logits,
            "transition_logits": transition_logits,
            "scale_attention": scale_attention,
            "scale_weights": scale_weights,
            "scale_ids": scale_ids,
            "part_ids": part_ids,
            "representation": representation,
        }

