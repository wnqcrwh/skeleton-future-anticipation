import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_USE_SHM", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP

from skeleton_future_anticipation.losses import (
    SkeletonFutureLoss,
    distributed_masked_mean_for_backward,
)


class TinyGroundingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.2, -0.1, 0.3, -0.2]))

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        batch = inputs.shape[0]
        score = self.weight[0].expand(batch)
        logits = torch.stack((score, -score), dim=-1)
        return {
            "logits": logits,
            "skeleton_logits": logits,
            "object_logits": self.weight.expand(batch, 1, 4),
            "object_grid_size": torch.tensor([2, 2]),
            "object_centers": torch.zeros(batch, 1, 2),
            "predicted_view": torch.zeros(batch, 2),
            "past_body_centers": torch.zeros(batch, 3, 2),
            "past_body_route_valid": torch.ones(batch, 3, dtype=torch.bool),
            "future_pose2d": torch.zeros(batch, 3, 17, 2),
            "future_hazard_logits": torch.zeros(batch, 3, 2),
        }


def grounding_criterion() -> SkeletonFutureLoss:
    return SkeletonFutureLoss(
        semantic_weight=0,
        semantic_multiscale_weight=0,
        skeleton_weight=0,
        future_branch_weight=0,
        grounding_weight=1,
        grounding_mode_weight=0,
        view_weight=0,
        transition_weight=0,
        trajectory_weight=0,
        order_weight=0,
        hierarchy_weight=0,
        smoothness_weight=0,
        hand_select_weight=0,
        hand_wrist_weight=0,
        hand_semantic_weight=0,
    )


def _gloo_worker(rank: int, init_file: str, output: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)

    def update(inputs: torch.Tensor, seed: int) -> dict[str, torch.Tensor]:
        torch.manual_seed(seed)
        model = DDP(nn.Linear(1, 1, bias=False))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        optimizer.zero_grad()
        local_sum = model(inputs).square().sum()
        distributed_masked_mean_for_backward(
            local_sum,
            torch.tensor(inputs.shape[0]),
            enabled=True,
        ).backward()
        optimizer.step()
        return model.module.state_dict()

    unequal_inputs = torch.tensor([[1.0]]) if rank == 0 else torch.tensor([[2.0], [3.0], [4.0]])
    unequal_state = update(unequal_inputs, 11)
    zero_inputs = torch.tensor([[1.0], [2.0]]) if rank == 0 else torch.empty(0, 1)
    zero_state = update(zero_inputs, 17)
    reduced = torch.tensor(float(rank + 1))
    dist.all_reduce(reduced)
    assert reduced.item() == 3
    if rank == 0:
        torch.save({"unequal": unequal_state, "zero": zero_state}, output)
    dist.barrier()
    dist.destroy_process_group()


def _criterion_gloo_worker(rank: int, init_file: str, output: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    model = DDP(TinyGroundingModel())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    outputs = model(torch.zeros(1, 1))
    valid = torch.tensor([[rank == 0]])
    mask = torch.zeros(1, 1, 2, 2)
    confidence = torch.zeros(1, 1)
    if rank == 0:
        mask[0, 0, 0, 0] = 1
        confidence[0, 0] = 1
    loss = grounding_criterion()(
        outputs,
        torch.zeros(1, dtype=torch.long),
        interaction_object_mask=mask,
        interaction_object_valid=valid,
        interaction_object_confidence=confidence,
    )["loss"]
    assert torch.isfinite(loss)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if rank == 0:
        torch.save(model.module.state_dict(), output)
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.skipif(
    sys.platform == "darwin",
    reason="sandboxed macOS cannot bind the Gloo loopback transport",
)
def test_cpu_gloo_unequal_mask_counts_match_single_process_and_rank0_checkpoint(
    tmp_path: Path,
) -> None:
    init_file = tmp_path / "gloo-init"
    output = tmp_path / "rank0.pt"
    mp.spawn(_gloo_worker, args=(str(init_file), str(output)), nprocs=2, join=True)
    assert output.is_file()

    distributed_states = torch.load(output, map_location="cpu", weights_only=True)
    for name, seed, inputs in (
        ("unequal", 11, torch.tensor([[1.0], [2.0], [3.0], [4.0]])),
        ("zero", 17, torch.tensor([[1.0], [2.0]])),
    ):
        torch.manual_seed(seed)
        reference = nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
        optimizer.zero_grad()
        reference(inputs).square().mean().backward()
        optimizer.step()
        assert torch.allclose(reference.weight, distributed_states[name]["weight"], atol=1e-6)


@pytest.mark.skipif(
    sys.platform == "darwin",
    reason="sandboxed macOS cannot bind the Gloo loopback transport",
)
def test_grounding_criterion_ddp_handles_one_rank_with_zero_valid_frames(tmp_path: Path) -> None:
    init_file = tmp_path / "criterion-gloo-init"
    output = tmp_path / "criterion-rank0.pt"
    mp.spawn(_criterion_gloo_worker, args=(str(init_file), str(output)), nprocs=2, join=True)

    reference = TinyGroundingModel()
    optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
    outputs = reference(torch.zeros(2, 1))
    mask = torch.zeros(2, 1, 2, 2)
    mask[0, 0, 0, 0] = 1
    loss = grounding_criterion()(
        outputs,
        torch.zeros(2, dtype=torch.long),
        interaction_object_mask=mask,
        interaction_object_valid=torch.tensor([[True], [False]]),
        interaction_object_confidence=torch.tensor([[1.0], [0.0]]),
    )["loss"]
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    distributed = torch.load(output, map_location="cpu", weights_only=True)
    assert torch.allclose(reference.weight, distributed["weight"], atol=1e-6)
