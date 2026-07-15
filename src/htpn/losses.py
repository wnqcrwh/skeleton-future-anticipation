from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class AnticipationLoss(nn.Module):
    """Primary semantic-label objective plus optional transition sparsity."""

    def __init__(self, transition_sparsity_weight: float = 0.0) -> None:
        super().__init__()
        self.transition_sparsity_weight = transition_sparsity_weight

    def forward(
        self, outputs: dict[str, torch.Tensor], targets: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        classification = F.cross_entropy(outputs["logits"], targets)
        # Part transitions are latent unless reliable part-level boundary labels are available.
        # A small L1 penalty prevents every part from appearing active all the time.
        sparsity = outputs["transition_logits"].sigmoid().mean()
        total = classification + self.transition_sparsity_weight * sparsity
        return {"loss": total, "classification": classification, "transition_sparsity": sparsity}

