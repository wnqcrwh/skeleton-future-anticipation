from __future__ import annotations

from dataclasses import dataclass

import torch

COCO17_JOINT_NAMES = (
    "nose",
    "left-eye",
    "right-eye",
    "left-ear",
    "right-ear",
    "left-shoulder",
    "right-shoulder",
    "left-elbow",
    "right-elbow",
    "left-wrist",
    "right-wrist",
    "left-hip",
    "right-hip",
    "left-knee",
    "right-knee",
    "left-ankle",
    "right-ankle",
)


@dataclass(frozen=True)
class PartDefinition:
    name: str
    joints: tuple[int, ...]


def coco17_parts() -> tuple[PartDefinition, ...]:
    """Fine parts that can express distal-to-proximal transition order."""

    return (
        PartDefinition("head", (0, 1, 2, 3, 4)),
        PartDefinition("torso", (5, 6, 11, 12)),
        PartDefinition("left_elbow", (7,)),
        PartDefinition("left_wrist", (9,)),
        PartDefinition("right_elbow", (8,)),
        PartDefinition("right_wrist", (10,)),
        PartDefinition("left_knee", (13,)),
        PartDefinition("left_ankle", (15,)),
        PartDefinition("right_knee", (14,)),
        PartDefinition("right_ankle", (16,)),
    )


def anatomical_edges(
    parts: tuple[PartDefinition, ...], *, include_root: bool = False
) -> tuple[tuple[int, int], ...]:
    """Return directed parent-to-child edges for the available named parts."""

    indices = {part.name: index for index, part in enumerate(parts)}
    named_edges = (
        ("torso", "head"),
        ("torso", "left_elbow"),
        ("left_elbow", "left_wrist"),
        ("torso", "right_elbow"),
        ("right_elbow", "right_wrist"),
        ("torso", "left_knee"),
        ("left_knee", "left_ankle"),
        ("torso", "right_knee"),
        ("right_knee", "right_ankle"),
    )
    edges = tuple(
        (indices[parent], indices[child])
        for parent, child in named_edges
        if parent in indices and child in indices
    )
    if include_root and "torso" in indices:
        edges = ((len(parts), indices["torso"]),) + edges
    return edges


def part_membership_matrix(
    parts: tuple[PartDefinition, ...], num_joints: int
) -> torch.Tensor:
    matrix = torch.zeros(len(parts), num_joints)
    seen: set[int] = set()
    for part_index, part in enumerate(parts):
        if not part.joints:
            raise ValueError(f"Part {part.name!r} contains no joints")
        for joint in part.joints:
            if joint < 0 or joint >= num_joints or joint in seen:
                raise ValueError(f"Invalid or repeated joint {joint} in part {part.name!r}")
            matrix[part_index, joint] = 1
            seen.add(joint)
    if len(seen) != num_joints:
        raise ValueError("Part definitions must cover every joint exactly once")
    return matrix
