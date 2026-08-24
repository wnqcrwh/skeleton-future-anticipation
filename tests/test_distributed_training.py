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


def _gloo_worker(rank: int, init_file: str, output: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    torch.manual_seed(11)
    model = DDP(nn.Linear(2, 1, bias=False))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    inputs = torch.tensor([[1.0, float(rank + 1)]])
    targets = torch.tensor([[float(rank)]])
    optimizer.zero_grad()
    nn.functional.mse_loss(model(inputs), targets).backward()
    optimizer.step()
    reduced = torch.tensor(float(rank + 1))
    dist.all_reduce(reduced)
    assert reduced.item() == 3
    if rank == 0:
        torch.save(model.module.state_dict(), output)
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.skipif(
    sys.platform == "darwin",
    reason="sandboxed macOS cannot bind the Gloo loopback transport",
)
def test_cpu_gloo_two_process_gradient_equivalence_and_rank0_checkpoint(
    tmp_path: Path,
) -> None:
    init_file = tmp_path / "gloo-init"
    output = tmp_path / "rank0.pt"
    mp.spawn(_gloo_worker, args=(str(init_file), str(output)), nprocs=2, join=True)
    assert output.is_file()

    torch.manual_seed(11)
    reference = nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
    inputs = torch.tensor([[1.0, 1.0], [1.0, 2.0]])
    targets = torch.tensor([[0.0], [1.0]])
    optimizer.zero_grad()
    nn.functional.mse_loss(reference(inputs), targets).backward()
    optimizer.step()
    distributed_state = torch.load(output, map_location="cpu", weights_only=True)
    assert torch.allclose(reference.weight, distributed_state["weight"], atol=1e-6)
