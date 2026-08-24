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

from skeleton_future_anticipation.losses import distributed_masked_mean_for_backward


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
