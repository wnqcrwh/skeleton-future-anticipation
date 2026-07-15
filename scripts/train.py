from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from htpn import HTPN, HTPNConfig
from htpn.data import SkeletonAnticipationDataset, synthetic_sequences
from htpn.losses import AnticipationLoss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train HTPN")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--num-classes", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.synthetic and args.data is None:
        raise SystemExit("Provide --data FILE or use --synthetic for a smoke run")

    config = HTPNConfig(num_classes=args.num_classes)
    if args.synthetic:
        sequences, labels = synthetic_sequences(
            num_sequences=4,
            frames=config.observation_frames + 120,
            joints=config.num_joints,
            classes=args.num_classes,
        )
        dataset = SkeletonAnticipationDataset(
            sequences,
            labels,
            observation_frames=config.observation_frames,
            horizons_seconds=(0.5, 1.0, 2.0),
            fps=config.fps,
            stride=args.stride,
        )
    else:
        dataset = SkeletonAnticipationDataset.from_npz(
            args.data,
            observation_frames=config.observation_frames,
            horizons_seconds=(0.5, 1.0, 2.0),
            fps=config.fps,
            stride=args.stride,
        )

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    model = HTPN(config).to(args.device)
    criterion = AnticipationLoss(transition_sparsity_weight=1e-3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.05)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        examples = 0
        for batch in loader:
            skeleton = batch["skeleton"].to(args.device)
            horizon = batch["horizon"].to(args.device)
            targets = batch["target"].to(args.device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(skeleton, horizon)
            losses = criterion(outputs, targets)
            losses["loss"].backward()
            optimizer.step()

            total_loss += losses["loss"].item() * len(targets)
            correct += (outputs["logits"].argmax(dim=-1) == targets).sum().item()
            examples += len(targets)

        print(
            f"epoch={epoch} loss={total_loss / examples:.4f} "
            f"accuracy={correct / examples:.4f} samples={examples}"
        )


if __name__ == "__main__":
    main()

