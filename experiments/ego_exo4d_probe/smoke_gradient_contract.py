from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

from skeleton_future_anticipation import training


def _nonzero_finite_gradient(module: torch.nn.Module, name: str) -> float:
    gradients = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
    if not gradients or any(not torch.isfinite(gradient).all() for gradient in gradients):
        raise RuntimeError(f"{name} gradient is missing or non-finite")
    magnitude = sum(float(gradient.detach().abs().sum()) for gradient in gradients)
    if not math.isfinite(magnitude) or magnitude <= 0:
        raise RuntimeError(f"{name} gradient is zero")
    return magnitude


def _assert_static_route(outputs: dict[str, torch.Tensor], *, raw_must_match: bool) -> float:
    raw = outputs["future_pose2d_raw"]
    routed = outputs["future_pose2d"]
    first_step = routed.select(-3, 0).unsqueeze(-3).expand_as(routed)
    if not torch.equal(routed, first_step):
        raise RuntimeError("alpha=0 future route is not the static last-pose route")
    raw_offset = float((raw - routed).detach().abs().sum())
    if raw_must_match and raw_offset != 0:
        raise RuntimeError("fresh raw forecast perturbs the alpha=0 route")

    weights = outputs["frame_part_weights"]
    positive = weights > 0
    supported = positive.sum(dim=-1)
    if not (supported > 0).any():
        raise RuntimeError("the real batch has no supported body-route frame")
    uniform = weights.sum(dim=-1, keepdim=True) / supported.clamp_min(1).unsqueeze(-1)
    error = torch.where(positive, (weights - uniform).abs(), torch.zeros_like(weights))
    if float(error.max()) > 1e-6:
        raise RuntimeError("alpha=0 body route is not uniform over valid parts")
    return raw_offset


def run_gradient_contract(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    raw_batch: dict[str, Any],
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    *,
    grad_clip: float = 1.0,
    autocast_dtype: torch.dtype | None = None,
) -> dict[str, float | int]:
    """Check the two-step future-trajectory gradient contract on one annotation."""

    base_model = getattr(model, "module", model)
    base_model.set_dynamic_routing_alpha(0.0)
    batch = training.move_batch_to_device(raw_batch, device)
    if batch["target"].shape != (1,) or batch["horizon"].shape != (1, 4):
        raise RuntimeError("gradient smoke requires one annotation with four horizons")
    required_horizons = batch["horizon"].new_tensor((0.5, 1.0, 2.0, 4.0))
    if not torch.equal(batch["horizon"][0], required_horizons):
        raise RuntimeError("gradient smoke batch does not contain the fixed four horizons")
    teacher_valid = batch.get("future_pose2d_valid")
    if not isinstance(teacher_valid, torch.Tensor) or not bool(teacher_valid.any()):
        raise RuntimeError("gradient smoke batch has no valid future-pose target")

    forward_calls = 0

    def check_forward_inputs(
        _module: torch.nn.Module,
        positional: tuple[Any, ...],
        keyword: dict[str, Any],
    ) -> None:
        nonlocal forward_calls
        forward_calls += 1
        if len(positional) != 3 or set(keyword) - {"scene_patch_valid"}:
            raise RuntimeError("teacher or class target entered model.forward")

    hook = base_model.register_forward_pre_hook(check_forward_inputs, with_kwargs=True)
    model.train()
    criterion.train()
    training.freeze_batchnorm_running_stats(base_model.local_video_encoder)
    report: dict[str, float | int] = {}
    try:
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                outputs, losses = training._forward_loss(model, criterion, batch)
            if not torch.isfinite(losses["loss"]):
                raise RuntimeError(f"step {step + 1} loss is non-finite")
            count = losses.get("trajectory_raw_count")
            if count is None or not torch.isfinite(count) or float(count) <= 0:
                raise RuntimeError("trajectory effective count is zero or non-finite")
            transition_count = losses.get("transition_raw_count")
            if (
                transition_count is None
                or not torch.isfinite(transition_count)
                or float(transition_count) <= 0
            ):
                raise RuntimeError("transition effective count is zero or non-finite")
            if step == 0:
                report["trajectory_effective_count"] = float(count)
                report["transition_effective_count"] = float(transition_count)
                report["transition_event_count"] = float(losses["transition_event_count"])
                report["initial_raw_offset_l1"] = _assert_static_route(outputs, raw_must_match=True)

            losses["loss"].backward()
            if step == 0:
                report["pose_head_grad_l1_step1"] = _nonzero_finite_gradient(
                    base_model.future_transition.pose_head, "pose head"
                )
                report["part_head_grad_l1_step1"] = _nonzero_finite_gradient(
                    base_model.future_transition.part_head, "part head"
                )
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                with torch.no_grad():
                    post_step_outputs, _ = training._forward_loss(model, criterion, batch)
                learned_offset = _assert_static_route(post_step_outputs, raw_must_match=False)
                if learned_offset <= 0:
                    raise RuntimeError("pose head update did not change the raw forecast")
                report["raw_offset_l1_after_step1"] = learned_offset
            else:
                report["future_decoder_grad_l1_step2"] = _nonzero_finite_gradient(
                    base_model.future_transition.decoder, "future decoder"
                )
    finally:
        hook.remove()

    report["model_forward_calls"] = forward_calls
    report["dynamic_routing_alpha"] = float(base_model.dynamic_routing_alpha)
    return report


class _SmokeComplete(Exception):
    def __init__(self, report: dict[str, float | int]) -> None:
        self.report = report


def _validate_completed_static_checkpoint(path: Path) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    arguments = checkpoint.get("arguments") if isinstance(checkpoint, dict) else None
    if (
        not isinstance(checkpoint, dict)
        or not isinstance(checkpoint.get("epoch"), int)
        or checkpoint["epoch"] < 0
        or checkpoint.get("progress") is not None
        or not isinstance(arguments, dict)
        or arguments.get("experiment_variant") != "static-routing"
    ):
        raise ValueError("gradient smoke requires a completed static-routing checkpoint")


def _validate_smoke_initialization(args: Any) -> str:
    if args.transfer_static_to_full:
        if args.resume is None:
            raise ValueError("static-transfer gradient smoke requires --resume")
        _validate_completed_static_checkpoint(args.resume)
        return "static_transfer"
    if args.resume is not None:
        raise ValueError("from-scratch gradient smoke cannot use --resume")
    return "from_scratch"


def main(argv: Iterable[str] | None = None) -> None:
    args = training.parse_args(list(argv) if argv is not None else None)
    if (
        args.experiment_variant != "full"
        or args.trajectory_weight <= 0
        or args.transition_weight <= 0
        or args.evaluate_only
    ):
        raise ValueError(
            "use the formal full command with positive trajectory and transition losses, "
            "without evaluate-only"
        )
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("gradient smoke must run as one direct process, not under torchrun")
    initialization = _validate_smoke_initialization(args)

    args.annotations_per_gpu = 1
    args.workers = 0
    args.checkpoint_every_batches = 0
    args.ddp = "off"
    args.execution_mode = "gradient-contract-smoke"
    original_run_epoch = training.run_epoch

    def intercept_run_epoch(
        model: torch.nn.Module,
        criterion: torch.nn.Module,
        loader,
        device: torch.device,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        grad_clip: float = 1.0,
        autocast_dtype: torch.dtype | None = None,
        **_unused: Any,
    ) -> dict[str, float]:
        if optimizer is None:
            raise RuntimeError("gradient smoke reached validation before its training batch")
        try:
            raw_batch = next(iter(loader))
        except StopIteration as error:
            raise RuntimeError("formal training loader produced no annotation") from error
        raise _SmokeComplete(
            run_gradient_contract(
                model,
                criterion,
                raw_batch,
                device,
                optimizer,
                grad_clip=grad_clip,
                autocast_dtype=autocast_dtype,
            )
        )

    training.run_epoch = intercept_run_epoch
    try:
        with tempfile.TemporaryDirectory(prefix="sfa-gradient-contract-") as temporary:
            args.output_dir = Path(temporary)
            try:
                training._train_worker(args)
            except _SmokeComplete as complete:
                print(
                    json.dumps(
                        {
                            "event": "gradient_contract_smoke_passed",
                            "initialization": initialization,
                            "checkpoint": str(args.resume) if args.resume is not None else None,
                            **complete.report,
                        },
                        sort_keys=True,
                    )
                )
                return
    finally:
        training.run_epoch = original_run_epoch
    raise RuntimeError("gradient smoke did not intercept the first training batch")


if __name__ == "__main__":
    main()
