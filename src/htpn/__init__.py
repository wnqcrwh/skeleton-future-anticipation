"""Skeleton-driven future-view action anticipation."""

from .config import SkeletonFutureConfig, TemporalSlice
from .ego_exo4d import (
    TeacherTimeline,
    audit_egopose_coverage,
    build_teacher_timeline,
    timestamp_to_frame,
)
from .losses import SkeletonFutureLoss, future_3d_onset_target
from .model import (
    DINOv2Encoder,
    FutureTransitionPredictor,
    FutureViewPredictor,
    ObjectRouter,
    SkeletonFutureAnticipator,
    SkeletonTransitionEncoder,
    TubeCropper,
    X3DFeatureEncoder,
)
from .parts import PartDefinition, coco17_parts

__all__ = [
    "DINOv2Encoder",
    "FutureTransitionPredictor",
    "FutureViewPredictor",
    "ObjectRouter",
    "PartDefinition",
    "SkeletonFutureAnticipator",
    "SkeletonFutureConfig",
    "SkeletonFutureLoss",
    "SkeletonTransitionEncoder",
    "TeacherTimeline",
    "TemporalSlice",
    "TubeCropper",
    "X3DFeatureEncoder",
    "audit_egopose_coverage",
    "build_teacher_timeline",
    "coco17_parts",
    "future_3d_onset_target",
    "timestamp_to_frame",
]
