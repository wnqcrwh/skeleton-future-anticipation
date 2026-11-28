from __future__ import annotations

import math

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from .temporal import bounded_interpolation_valid, interpolate_missing


def distributed_masked_mean_for_backward(
    local_sum: torch.Tensor,
    local_count: torch.Tensor,
    *,
    enabled: bool,
) -> torch.Tensor:
    """Normalize DDP gradients by the global valid count without syncing numerators."""

    count = local_count.to(device=local_sum.device, dtype=local_sum.dtype).detach()
    if not enabled or not dist.is_available() or not dist.is_initialized():
        return local_sum / count.clamp_min(1)
    global_count = count.clone()
    dist.all_reduce(global_count)
    if float(global_count) <= 0:
        return local_sum * 0
    return local_sum * dist.get_world_size() / global_count


def canonical_curve_statistics(
    values: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    num_steps: int = 16,
    max_gap_frames: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resample a predicted route before measuring second-difference energy."""

    if values.ndim < 3 or values.shape[1] < 1 or num_steps < 3 or max_gap_frames < 0:
        raise ValueError("curve values must be [B,T,...] and num_steps must be at least 3")
    batch, steps = values.shape[:2]
    if valid is None:
        source_valid = torch.ones(batch, steps, device=values.device, dtype=torch.bool)
    else:
        if valid.shape != values.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("curve validity must be boolean [B,T]")
        source_valid = valid
    source_supported = bounded_interpolation_valid(source_valid, max_gap_frames)
    has_valid = source_valid.any(dim=1)
    safe_valid = source_valid.clone()
    safe_valid[~has_valid, 0] = True
    flattened = values.reshape(batch, steps, -1)
    flattened = torch.where(source_valid[..., None], flattened, torch.zeros_like(flattened))
    flattened = interpolate_missing(flattened, safe_valid)

    if steps == 1:
        resampled = flattened.expand(-1, num_steps, -1)
        curve_valid = source_supported.expand(-1, num_steps)
    else:
        positions = torch.linspace(
            0, steps - 1, num_steps, device=values.device, dtype=values.dtype
        )
        left = positions.floor().long()
        right = (left + 1).clamp_max(steps - 1)
        weight = (positions - left).reshape(1, num_steps, 1)
        resampled = (
            flattened.index_select(1, left) * (1 - weight)
            + flattened.index_select(1, right) * weight
        )
        curve_valid = source_supported.index_select(1, left) & source_supported.index_select(
            1, right
        )
    second_difference = resampled[:, 2:] - 2 * resampled[:, 1:-1] + resampled[:, :-2]
    second_valid = curve_valid[:, 2:] & curve_valid[:, 1:-1] & curve_valid[:, :-2]
    energy = second_difference.square().sum(dim=-1)
    return (energy * second_valid).sum(), second_valid.sum()


class SkeletonFutureLoss(nn.Module):
    """Past-only training objective for semantic prediction and grounded routing."""

    def __init__(
        self,
        *,
        semantic_weight: float = 1.0,
        semantic_temperature: float = 0.07,
        prototype_temperature: float = 0.2,
        semantic_coverage_weight: float = 0.1,
        minimum_temporal_entropy_fraction: float = 0.5,
        minimum_scale_entropy_fraction: float = 0.5,
        semantic_multiscale_weight: float = 0.05,
        skeleton_weight: float = 0.3,
        future_branch_weight: float = 0.5,
        grounding_weight: float = 0.0,
        grounding_mode_weight: float = 0.1,
        grounding_margin: float = 0.1,
        smoothness_weight: float = 0.02,
        distributed_backward: bool = True,
    ) -> None:
        super().__init__()
        weights = (
            semantic_weight,
            semantic_coverage_weight,
            semantic_multiscale_weight,
            skeleton_weight,
            future_branch_weight,
            grounding_weight,
            grounding_mode_weight,
            smoothness_weight,
        )
        if not all(math.isfinite(value) and value >= 0 for value in weights):
            raise ValueError("loss weights must be finite and non-negative")
        if not all(
            math.isfinite(value) and value > 0
            for value in (semantic_temperature, prototype_temperature)
        ):
            raise ValueError("semantic temperatures must be positive")
        entropy_fractions = (
            minimum_temporal_entropy_fraction,
            minimum_scale_entropy_fraction,
        )
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in entropy_fractions):
            raise ValueError("minimum semantic entropy fractions must be in [0,1]")
        if not math.isfinite(grounding_margin) or grounding_margin < 0:
            raise ValueError("grounding_margin must be finite and non-negative")
        self.semantic_weight = semantic_weight
        self.semantic_temperature = semantic_temperature
        self.prototype_temperature = prototype_temperature
        self.semantic_coverage_weight = semantic_coverage_weight
        self.minimum_temporal_entropy_fraction = minimum_temporal_entropy_fraction
        self.minimum_scale_entropy_fraction = minimum_scale_entropy_fraction
        self.semantic_multiscale_weight = semantic_multiscale_weight
        self.skeleton_weight = skeleton_weight
        self.future_branch_weight = future_branch_weight
        self.grounding_weight = grounding_weight
        self.grounding_mode_weight = grounding_mode_weight
        self.grounding_margin = grounding_margin
        self.smoothness_weight = smoothness_weight
        self.distributed_backward = distributed_backward

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: torch.Tensor,
        *,
        interaction_object_mask: torch.Tensor | None = None,
        interaction_object_valid: torch.Tensor | None = None,
        interaction_object_confidence: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if outputs["logits"].ndim == 3:
            batch, horizons = outputs["logits"].shape[:2]
            if horizons != 4 or targets.shape != (batch,):
                raise ValueError("annotation loss requires logits [B,4,C] and targets [B]")
            flat_outputs = {
                name: value.flatten(0, 1)
                if isinstance(value, torch.Tensor)
                and value.ndim >= 2
                and value.shape[:2] == (batch, horizons)
                else value
                for name, value in outputs.items()
            }

            def flatten(value: torch.Tensor | None) -> torch.Tensor | None:
                if value is not None and value.ndim >= 2 and value.shape[:2] == (batch, horizons):
                    return value.flatten(0, 1)
                return value

            return self.forward(
                flat_outputs,
                targets[:, None].expand(-1, horizons).reshape(-1),
                interaction_object_mask=flatten(interaction_object_mask),
                interaction_object_valid=flatten(interaction_object_valid),
                interaction_object_confidence=flatten(interaction_object_confidence),
            )

        if targets.ndim != 1 or outputs["logits"].shape[0] != targets.shape[0]:
            raise ValueError("targets must contain one class index per prediction")
        statistics: dict[str, torch.Tensor] = {}

        def masked_mean(name: str, value_sum: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
            statistics[f"{name}_sum"] = value_sum.detach()
            statistics[f"{name}_count"] = count.detach().to(value_sum.dtype)
            return distributed_masked_mean_for_backward(
                value_sum, count, enabled=self.distributed_backward
            )

        zero = outputs["logits"].sum() * 0
        count = outputs["logits"].new_tensor(targets.numel())
        semantic_values = F.cross_entropy(
            outputs["logits"] / self.semantic_temperature, targets, reduction="none"
        )
        semantic = masked_mean("semantic", semantic_values.sum(), count)
        skeleton = zero
        if self.skeleton_weight:
            if "skeleton_logits" not in outputs:
                raise ValueError("skeleton_logits are required for the skeleton branch")
            skeleton_values = F.cross_entropy(
                outputs["skeleton_logits"] / self.semantic_temperature,
                targets,
                reduction="none",
            )
            skeleton = masked_mean("skeleton", skeleton_values.sum(), count)

        future_branch = zero
        if self.future_branch_weight:
            if "routed_logits" not in outputs:
                raise ValueError("routed_logits are required for the future-routing branch")
            values = F.cross_entropy(
                outputs["routed_logits"] / self.semantic_temperature,
                targets,
                reduction="none",
            )
            future_branch = masked_mean("future_branch", values.sum(), count)

        semantic_multiscale = zero
        semantic_contrast = zero
        semantic_temporal_coverage = zero
        semantic_scale_coverage = zero
        if self.semantic_multiscale_weight:
            required = (
                "semantic_query",
                "scale_semantics",
                "scale_valid",
                "token_attention_logits",
                "token_valid",
                "token_scale_ids",
                "token_time_centers",
                "class_text_embeddings",
            )
            if any(name not in outputs for name in required):
                raise ValueError("multi-scale semantic outputs are incomplete")
            query = outputs["semantic_query"]
            scale_semantics = outputs["scale_semantics"]
            scale_valid = outputs["scale_valid"]
            token_logits = outputs["token_attention_logits"]
            token_valid = outputs["token_valid"]
            scale_ids = outputs["token_scale_ids"]
            time_centers = outputs["token_time_centers"]
            if scale_valid.shape != scale_semantics.shape[:2] or scale_valid.dtype != torch.bool:
                raise ValueError("scale_valid must be boolean and match scale_semantics")
            if token_logits.shape != token_valid.shape or token_valid.dtype != torch.bool:
                raise ValueError("token attention and validity must match")
            if scale_ids.shape != (token_valid.shape[1],) or scale_ids.dtype != torch.long:
                raise ValueError("token_scale_ids must identify every token")
            if time_centers.shape != scale_ids.shape or not torch.isfinite(time_centers).all():
                raise ValueError("token_time_centers must be finite and identify every token")
            if not token_valid.any(dim=-1).all():
                raise ValueError("every sample needs at least one valid semantic token")

            prototypes = outputs["class_text_embeddings"]
            target_prototypes = prototypes.index_select(0, targets)
            soft_targets = (
                target_prototypes @ prototypes.transpose(0, 1) / self.prototype_temperature
            ).softmax(dim=-1)
            query_log_probs = (
                query @ prototypes.transpose(0, 1) / self.semantic_temperature
            ).log_softmax(dim=-1)
            query_contrast = -(soft_targets.detach() * query_log_probs).sum(dim=-1).mean()

            token_log_mass = F.log_softmax(
                token_logits.masked_fill(~token_valid, -torch.inf), dim=-1
            )
            scale_log_mass = []
            for scale_index in range(scale_semantics.shape[1]):
                mask = token_valid & (scale_ids[None] == scale_index)
                scale_log_mass.append(
                    torch.logsumexp(token_log_mass.masked_fill(~mask, -torch.inf), dim=-1)
                )
            scale_log_mass = torch.stack(scale_log_mass, dim=-1)
            scale_mass = torch.where(scale_valid, scale_log_mass.exp(), 0)
            scale_entropy = -(scale_mass * torch.where(scale_valid, scale_log_mass, 0)).sum(dim=-1)
            max_scale_entropy = scale_valid.sum(dim=-1).to(scale_entropy.dtype).log()
            semantic_scale_coverage = F.relu(
                self.minimum_scale_entropy_fraction * max_scale_entropy - scale_entropy
            ).mean()

            bins = scale_semantics.shape[1]
            age = (-time_centers).clamp_min(0)
            time_ids = ((age / age.max().clamp_min(1e-8)) * bins).floor().long().clamp_max(bins - 1)
            time_log_mass = []
            time_valid = []
            for time_index in range(bins):
                mask = token_valid & (time_ids[None] == time_index)
                time_valid.append(mask.any(dim=-1))
                time_log_mass.append(
                    torch.logsumexp(token_log_mass.masked_fill(~mask, -torch.inf), dim=-1)
                )
            time_valid = torch.stack(time_valid, dim=-1)
            time_log_mass = torch.stack(time_log_mass, dim=-1)
            time_mass = torch.where(time_valid, time_log_mass.exp(), 0)
            time_entropy = -(time_mass * torch.where(time_valid, time_log_mass, 0)).sum(dim=-1)
            max_time_entropy = time_valid.sum(dim=-1).to(time_entropy.dtype).log()
            semantic_temporal_coverage = F.relu(
                self.minimum_temporal_entropy_fraction * max_time_entropy - time_entropy
            ).mean()

            scale_log_probs = (
                scale_semantics @ prototypes.transpose(0, 1) / self.semantic_temperature
            ).log_softmax(dim=-1)
            scale_contrast = -torch.einsum("bc,bsc->bs", soft_targets.detach(), scale_log_probs)
            scale_contrast = (scale_contrast * scale_mass.detach()).sum(dim=-1).mean()
            semantic_contrast = 0.5 * (query_contrast + scale_contrast)
            semantic_multiscale = semantic_contrast + self.semantic_coverage_weight * (
                semantic_temporal_coverage + semantic_scale_coverage
            )

        grounding = zero
        grounding_mass = zero
        grounding_mode = zero
        grounding_valid_count = zero.detach()
        attention_mass_inside_object = zero.detach()
        if self.grounding_weight:
            if interaction_object_mask is None:
                raise ValueError("interaction_object_mask is required for grounding")
            object_logits = outputs.get("object_logits")
            grid_size = outputs.get("object_grid_size")
            if object_logits is None or grid_size is None or grid_size.shape != (2,):
                raise ValueError("object logits and a two-dimensional grid are required")
            expected = (*object_logits.shape[:2], *grid_size.tolist())
            if interaction_object_mask.shape != expected:
                raise ValueError("interaction_object_mask must match the router grid")
            object_mask = interaction_object_mask.to(
                device=object_logits.device, dtype=object_logits.dtype
            ).flatten(2)
            if (
                not torch.isfinite(object_mask).all()
                or ((object_mask < 0) | (object_mask > 1)).any()
            ):
                raise ValueError("interaction_object_mask must contain values in [0,1]")
            if interaction_object_valid is None:
                valid = torch.ones(
                    object_logits.shape[:2], device=object_logits.device, dtype=torch.bool
                )
            else:
                if (
                    interaction_object_valid.shape != object_logits.shape[:2]
                    or interaction_object_valid.dtype != torch.bool
                ):
                    raise ValueError("interaction_object_valid must be boolean [B,scout_frames]")
                valid = interaction_object_valid.to(object_logits.device)
            if interaction_object_confidence is None:
                confidence = valid.to(object_logits.dtype)
            else:
                if interaction_object_confidence.shape != valid.shape:
                    raise ValueError("interaction_object_confidence must match validity")
                confidence = interaction_object_confidence.to(object_logits)
                if (
                    not torch.isfinite(confidence).all()
                    or ((confidence < 0) | (confidence > 1)).any()
                ):
                    raise ValueError("interaction_object_confidence must be in [0,1]")
            positive = object_mask > 0
            if (valid & ~positive.any(dim=-1)).any():
                raise ValueError("every valid grounded frame needs a positive patch")
            grounding_valid_count = valid.sum().to(object_logits.dtype).detach()
            logits = object_logits[valid]
            positive_mask = positive[valid]
            weights = confidence[valid]
            log_probability = logits.log_softmax(dim=-1)
            inside_log_probability = torch.logsumexp(
                log_probability.masked_fill(~positive_mask, -torch.inf), dim=-1
            )
            mass_values = -inside_log_probability
            max_inside = logits.masked_fill(~positive_mask, -torch.inf).amax(dim=-1)
            max_outside = logits.masked_fill(positive_mask, -torch.inf).amax(dim=-1)
            mode_values = F.relu(max_outside - max_inside + self.grounding_margin)
            denominator = weights.sum()
            grounding_mass = masked_mean(
                "grounding_mass", (mass_values * weights).sum(), denominator
            )
            grounding_mode = masked_mean(
                "grounding_mode", (mode_values * weights).sum(), denominator
            )
            if valid.any():
                attention = logits.softmax(dim=-1)
                inside_mass = (attention * positive_mask).sum(dim=-1)
                attention_mass_inside_object = inside_mass.mean().detach()
                statistics["attention_mass_inside_object_sum"] = inside_mass.sum().detach()
                statistics["attention_mass_inside_object_count"] = inside_mass.new_tensor(
                    inside_mass.numel()
                )
            grounding = grounding_mass + self.grounding_mode_weight * grounding_mode

        smoothness = zero
        if self.smoothness_weight:
            required = (
                "past_body_centers",
                "past_body_route_valid",
                "object_centers",
                "future_pose2d",
            )
            if any(name not in outputs for name in required):
                raise ValueError("route outputs are required for smoothness")
            body_sum, body_count = canonical_curve_statistics(
                outputs["past_body_centers"], outputs["past_body_route_valid"]
            )
            object_sum, object_count = canonical_curve_statistics(outputs["object_centers"])
            future_sum, future_count = canonical_curve_statistics(outputs["future_pose2d"])
            body_smooth = masked_mean("body_smooth", body_sum, body_count)
            object_smooth = masked_mean("object_smooth", object_sum, object_count)
            future_smooth = masked_mean("future_smooth", future_sum, future_count)
            smoothness = body_smooth + object_smooth + future_smooth

        statistics["final_sum"] = statistics["semantic_sum"]
        statistics["final_count"] = statistics["semantic_count"]
        for name, value in (
            ("semantic_multiscale", semantic_multiscale),
            ("semantic_contrast", semantic_contrast),
            ("semantic_temporal_coverage", semantic_temporal_coverage),
            ("semantic_scale_coverage", semantic_scale_coverage),
            ("grounding", grounding),
            ("smoothness", smoothness),
        ):
            statistics.setdefault(f"{name}_sum", value.detach() * count)
            statistics.setdefault(f"{name}_count", count.detach())
        for name in ("grounding_mass", "grounding_mode"):
            statistics.setdefault(f"{name}_sum", zero.detach())
            statistics.setdefault(f"{name}_count", zero.detach())

        total = (
            self.semantic_weight * semantic
            + self.semantic_multiscale_weight * semantic_multiscale
            + self.skeleton_weight * skeleton
            + self.future_branch_weight * future_branch
            + self.grounding_weight * grounding
            + self.smoothness_weight * smoothness
        )
        return {
            "loss": total,
            "final": semantic,
            "semantic": semantic,
            "semantic_multiscale": semantic_multiscale,
            "semantic_contrast": semantic_contrast,
            "semantic_temporal_coverage": semantic_temporal_coverage,
            "semantic_scale_coverage": semantic_scale_coverage,
            "skeleton": skeleton,
            "future_branch": future_branch,
            "grounding": grounding,
            "grounding_mass": grounding_mass,
            "grounding_mode": grounding_mode,
            "grounding_valid_count": grounding_valid_count,
            "attention_mass_inside_object": attention_mass_inside_object,
            "smoothness": smoothness,
            **statistics,
        }
