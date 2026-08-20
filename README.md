# Skeleton-Driven Future-View Action Anticipation

This repository predicts a future Ego-Exo4D keystep label from causal past input:

\[
P(a_{t+h}\mid S^{2D}_{1:t}, V^{exo}_{1:t}, h)
\]

The deployed student uses only past exo RGB, tracked 2D skeleton, and the prediction horizon.
Training can additionally use actual future 3D body motion and synchronized future ego RGB as
privileged teachers.

## Model flow

```text
Deployment preprocessing
exo RGB -> person detector -> 2D pose -> identity tracking -> [60, 17, 3] skeleton

Past 2D skeleton
 -> 16 multi-scale slices x (10 fine body parts + 1 root-motion unit) = 176 tokens
 -> zero-initialized parent/child anatomical message passing
 -> 6-layer skeleton Transformer
 -> Future Transition Decoder
 -> 15 future-time bins x (10 parts + root motion)
 -> horizon-conditioned dynamic body route [60, 10]

4 past exo scout frames -> frozen DINOv2-S patches
past skeleton + scene + horizon -> predicted future-view embedding
predicted future view -> soft object route

past exo RGB -> dynamic body tube + soft object tube -> 16-frame shared headless X3D-S
             -> fuse tube, skeleton, and horizon features
             -> one of 278 official keystep labels

Training only
actual future 3D skeleton -> part-wise first motion-change onset and censoring targets
actual future ego RGB     -> frozen DINOv2 semantic target
```

This is an Ego-Exo4D-derived anticipation protocol, not the official trimmed-clip recognition
protocol. It reuses the official 278-label vocabulary and train/validation splits while
constructing half-open causal windows `[s-h-L, s-h)` that end `h` seconds before the target
keystep. The teacher onset search starts at `s-0.5`, so the minimum-horizon student and teacher
never consume the same frame.

## Temporal and anatomical representation

The past skeleton covers 4 seconds at 15 FPS. Every joint supplies normalized `x`, `y`, and a
confidence/validity value; velocity and acceleration are computed inside the model.

| Branch | History / slice | Slices |
|---|---:|---:|
| Short | 8 / 2 frames | 4 |
| Medium | 30 / 5 frames | 6 |
| Long | 60 / 10 frames | 6 |

The ten non-overlapping parts are head, torso, left/right elbow, left/right wrist, left/right knee,
and left/right ankle. A directed anatomical tree connects root to torso, torso to proximal parts,
and elbows/knees to wrists/ankles. Zero-initialized gates let the model learn how strongly parent
and child messages matter instead of imposing a fixed onset direction.

The person-centric reference is fixed for the whole sample. Use the unweighted bilateral pelvis
midpoint when it has at least half as many valid frames as the shoulder pair; otherwise use the
better-covered bilateral shoulder midpoint. Fall back to the unweighted centre of visible joints
only when neither pair exists. Pose-confidence fluctuations therefore cannot move the reference.
Missing reference frames are interpolated without switching anchor type. Body scale likewise uses
one canonical bilateral width for the sample. This prevents a missing hip from becoming a false
whole-body transition. An additional root-motion stream retains normalized image-plane body
velocity, acceleration, and scale change that would otherwise disappear under centring.
Interpolation is bounded to `max_root_gap_frames` (three frames by default); longer or one-sided
reference gaps mask the affected skeleton frames instead of inventing motion.
The all-visible-joint centre remains a last-resort local coordinate reference, but it never
supervises or activates the global root-motion token; root motion requires a bilateral pelvis or
shoulder anchor. Body crops interpolate only across the same short-gap limit and otherwise fall
back to the image centre.

The Future Transition Decoder predicts an independent motion-change hazard for each body part:

```text
future_hazard_logits: [B, 15, 11]
future_onset_probs:   [B, 15, 11]
future_part_activity: [B, 10]
future_root_activity: [B]
```

Hazards are converted to first-onset probabilities with a discrete survival model. The model
fuses each part's activity and activity-gated expected onset into an order-sensitive transition
embedding. That embedding conditions the body router, so two futures with the same active parts
but opposite start order produce different body tubes. The final classifier never receives the
transition or predicted-view embedding directly; both signals must affect the action through their
routed video tubes. The router combines transition order with past frame features and the horizon
to produce:

```text
frame_part_weights: [B, 60, 10]
body_route_supported: [B, 60]
```

These time-varying weights generate the body tube. Expected transition phase remains a learned
latent target rather than a human-annotated onset label.

## Training-only teachers and loss

For a target action beginning at `s`, the requested future 3D teacher window is
`[s-1.0, s+1.0]`, independent of the prediction horizon. `[s-1.0, s-0.5)` estimates the motion
baseline and onset search begins at `s-0.5`, so preparatory motion before the annotated action
start can be supervised. The window builder requires each horizon to be at least the configured
onset-search lead time, keeping teacher search frames out of the student's observation; the model
itself accepts any positive deployment horizon. The safe observed end is clipped at the target
action end or available pose data; the remainder is right-censored rather than padded.

The objective is:

```text
action CE
+ 0.30 * skeleton-only CE
+ 0.20 * future-ego cosine loss
+ 0.10 * part-wise discrete survival NLL
+ 0.05 * pairwise part-order loss
+ 0.05 * anatomical parent-child timing loss
+ 0.02 * body/object route curvature
```

The loss also returns `view_supervised_samples`, `transition_supervised_parts`,
`order_supervised_pairs`, and `hierarchy_supervised_edges`. Log these counts during training and
fail an experiment at the epoch level if privileged supervision coverage is unexpectedly zero.

The 3D teacher compares each part's centre velocity, signed internal deformation matrix, and
residual internal speed with their robust baselines. The deformation matrix retains rotation,
expansion, contraction, and shear direction, so these changes can trigger an onset while unchanged
continuous motion does not. Each part locks its available joint set at the search boundary. A
locked joint disappearing right-censors that part, while a newly visible joint cannot change the
aggregation mid-window. The transition likelihood begins at the explicit onset-search index and
stops at the observed onset or last source frame from which the configured sustained duration can
still be verified. The final unconfirmable frames are right-censored rather than labelled as
no-event evidence. The earlier baseline estimates the motion threshold only. Parts without one
complete sustained search interval or enough valid 3D context are masked out. After onset search
begins, the first missing
source-frame interval right-censors that part; later valid frames cannot resume supervision across
the gap. Source frames and onset events share the same frame-to-bin map over `[s-0.5, s+1.0]`, so
baseline-only bins are
not predicted and a real event cannot land in an unobserved bin. Right-censoring is determined on
the source-frame axis, so an empty bin caused only by temporal quantization is not mistaken for
missing pose. Quantization-only empty bins inside a continuously observed source interval remain
at risk, while a missing source frame at the search boundary disables that part instead of silently
left-truncating its likelihood. Body and object routes are resampled to the same temporal grid
before their curvature is combined.
The view teacher uses per-sample cosine loss, so batch size one still produces a gradient. Object
routing uses the local centroid around the strongest mode in the forward pass, preventing two
distant peaks from routing to empty space between objects. A straight-through global soft centroid
supplies backward gradients to every patch, including candidates outside the selected local mode.
Past scout-frame tokens receive their relative timestamps, so future-view prediction can distinguish
opposite scene progressions. Future ego supervision is uniformly capped at the configured scout
frame count before DINO encoding.

## Input contract

```python
outputs = model(
    exo_video,          # [B, T_video, 3, H, W], RGB in [0, 1]
    tracked_pose,       # [B, T>=60, 17, 3], most recent 60 frames are used
    horizon,            # [B], seconds before target action
    future_ego_video,   # optional training-only [B, T_future, 3, H, W]
    future_ego_valid,   # optional training-only [B, T_future] padding mask
)

losses = criterion(
    outputs,
    action_labels,                 # contiguous official label_id in [0, 277]
    future_pose3d=future_pose3d,   # training-only [B, T_teacher, 17, 3]
    future_pose3d_valid=valid3d,   # optional [B, T_teacher, 17]
    future_pose3d_search_start_index=search_start_index,
)
```

Set `SkeletonFutureLoss(teacher_fps=pose_fps)` to the actual 3D teacher sampling rate. Ego-Exo4D
v2 body pose is approximately 10 FPS even though its JSON keys are frame numbers on the 30 FPS
source-video clock. Therefore use `teacher_fps=10` for motion derivatives, but `source_fps=30`
when matching a timestamp to an annotation key. Minimum velocity-change thresholds are expressed
in normalized body scales per second.
Teacher root
interpolation is independently bounded by `max_root_gap_seconds=0.2`. Enabled privileged losses
require their corresponding teacher tensors; forgetting a teacher raises an error instead of
silently training a weaker baseline. To train an explicit ablation without a teacher, set that
teacher's loss weights to zero.

`tracked_pose[..., :2]` must be in `[-1, 1]` in the exo frame coordinate system used by
`grid_sample`. Non-finite coordinates and confidence below `min_pose_confidence` are masked before
motion computation; finite, confident coordinates outside this range are rejected. Consecutive
frames must belong to the same target person. A sequence with no valid skeleton frame is rejected
rather than silently routing to the image centre. If more than 60 pose frames are supplied, only
the most recent configured observation window is used; `exo_video` must cover that same time
interval even when RGB is temporally subsampled. Floating inputs are cast to the model parameter
dtype after range and finiteness validation. `exo_video` must contain at least `tube_frames`
(16 by default); the model uniformly selects exactly that many frames for both routed X3D tubes.

Raw `step_unique_id` values are not class indices. The annotation loader requires the official
`label_mapping.csv` when processed `label_id` values are absent.

For a clipped 3D teacher window, use `build_teacher_timeline(window, fps=pose_fps)`. Load or pad
pose on its returned fixed timestamp axis, combine `timeline.valid` with per-joint validity, and
pass the result as `future_pose3d_valid`. Pass the integer `timeline.search_start_index` to the
loss; frames before it estimate the noise baseline, while the fixed requested suffix maps to all
hazard bins
without stretching a censored suffix. `timeline.boundary_index` remains available for reporting
pre/post-action phase metrics but is not an additional training label. Use `timestamp_to_frame`
for the same deterministic half-up timestamp mapping used by the audit. The model and loss both use
the fixed COCO-17 part hierarchy defined in `parts.py`.

## Backbones and downloads

No import downloads data or weights. Pass already-loaded official backbones:

```python
from skeleton_future_anticipation import (
    DINOv2Encoder,
    SkeletonFutureAnticipator,
    X3DFeatureEncoder,
)

scene = DINOv2Encoder(already_loaded_dinov2_vits14)
tubes = X3DFeatureEncoder(already_loaded_headless_x3d_s, output_dim=256)
model = SkeletonFutureAnticipator(scene_encoder=scene, tube_encoder=tubes)
```

DINOv2-S is frozen by default; the shared X3D-S remains trainable. Tiny backbones exist only inside
tests. Dataset download commands are isolated in
[`download_subset.sh`](experiments/ego_exo4d_probe/download_subset.sh) and default to a dry run.

## Run validation

```bash
conda create -n skeleton-future-anticipation python=3.11 pip -y
conda activate skeleton-future-anticipation
python3 -m pip install -r requirements.txt
python3 -m pip install -e . --no-deps
pytest -q
```

The CPU tests verify pre-action and wrist-to-elbow-to-head onset order, static-noise rejection,
smoothed global root motion, hierarchy/root gradients, hazard censoring, non-finite confidence,
masked future-view padding, missing-frame route interpolation, right-censored teacher windows,
bounded root and crop gaps, rejection of single-joint root supervision, bimodal object routing,
causal windows, joint-level EgoPose coverage, and official label mapping behavior.

## Repository layout

```text
src/skeleton_future_anticipation/config.py    dimensions and multi-scale slices
src/skeleton_future_anticipation/parts.py     fine COCO-17 anatomical partition
src/skeleton_future_anticipation/model.py     skeleton student, predictors, routers, tubes
src/skeleton_future_anticipation/losses.py    future 3D target generator and objective
src/skeleton_future_anticipation/ego_exo4d.py labels, streams, pose adapters, and causal windows
src/skeleton_future_anticipation/baselines.py fair global-RGB and naive-fusion baselines
src/skeleton_future_anticipation/temporal.py  shared missing-frame interpolation
experiments/ego_exo4d_probe metadata audit and guarded download command
tests/                      CPU-only causality, order, gradient, and routing tests
```

`load_take_streams`, `build_sample_manifest`, `load_egopose_2d`, and `load_egopose_3d` implement the
metadata join and named-joint conversion against the downloaded v2 files. The manifest is deliberately
decode-free: video clipping, deployment-equivalent RTMPose tracking, and backbone preprocessing belong
in the dataloader rather than being hidden in annotation parsing.
