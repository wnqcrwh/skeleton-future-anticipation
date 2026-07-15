from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PartDefinition:
    """A named anatomical body part containing zero-based joint indices."""

    name: str
    joints: tuple[int, ...]


def ntu25_parts() -> tuple[PartDefinition, ...]:
    """A non-overlapping six-part split for the 25-joint NTU skeleton.

    The split is intentionally simple and should be replaced when another dataset uses a
    different joint convention. Every NTU joint appears exactly once.
    """

    return (
        PartDefinition("head", (2, 3, 20)),
        PartDefinition("torso", (0, 1, 4, 8, 12, 16)),
        PartDefinition("left_arm", (5, 6, 7, 21, 22)),
        PartDefinition("right_arm", (9, 10, 11, 23, 24)),
        PartDefinition("left_leg", (13, 14, 15)),
        PartDefinition("right_leg", (17, 18, 19)),
    )


def validate_parts(parts: tuple[PartDefinition, ...], num_joints: int) -> None:
    seen: set[int] = set()
    for part in parts:
        if not part.joints:
            raise ValueError(f"Part {part.name!r} contains no joints")
        for joint in part.joints:
            if joint < 0 or joint >= num_joints:
                raise ValueError(f"Joint {joint} in {part.name!r} is outside [0, {num_joints})")
            if joint in seen:
                raise ValueError(f"Joint {joint} occurs in more than one part")
            seen.add(joint)
    missing = set(range(num_joints)) - seen
    if missing:
        raise ValueError(f"Part definition does not cover joints: {sorted(missing)}")


def part_pool_matrix(
    parts: tuple[PartDefinition, ...], num_joints: int, *, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Return a mean-pooling matrix with shape [num_parts, num_joints]."""

    validate_parts(parts, num_joints)
    matrix = torch.zeros(len(parts), num_joints, dtype=dtype)
    for index, part in enumerate(parts):
        matrix[index, list(part.joints)] = 1.0 / len(part.joints)
    return matrix

