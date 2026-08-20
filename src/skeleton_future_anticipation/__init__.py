"""Skeleton-driven future-view action anticipation."""

from .baselines import GlobalContextBaseline
from .config import SkeletonFutureConfig, TemporalSlice
from .ego_exo4d import (
    EgoExo4DSample,
    SampledPose,
    TakeStreams,
    TeacherTimeline,
    audit_egopose_coverage,
    build_sample_manifest,
    build_teacher_timeline,
    load_egopose_2d,
    load_egopose_3d,
    load_take_streams,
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
from .parts import COCO17_JOINT_NAMES, PartDefinition, coco17_parts

__all__ = [
    "COCO17_JOINT_NAMES",
    "DINOv2Encoder",
    "EgoExo4DSample",
    "FutureTransitionPredictor",
    "FutureViewPredictor",
    "GlobalContextBaseline",
    "ObjectRouter",
    "PartDefinition",
    "SampledPose",
    "SkeletonFutureAnticipator",
    "SkeletonFutureConfig",
    "SkeletonFutureLoss",
    "SkeletonTransitionEncoder",
    "TakeStreams",
    "TeacherTimeline",
    "TemporalSlice",
    "TubeCropper",
    "X3DFeatureEncoder",
    "audit_egopose_coverage",
    "build_sample_manifest",
    "build_teacher_timeline",
    "coco17_parts",
    "future_3d_onset_target",
    "load_egopose_2d",
    "load_egopose_3d",
    "load_take_streams",
    "timestamp_to_frame",
]
