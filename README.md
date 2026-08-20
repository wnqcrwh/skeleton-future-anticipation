# Skeleton-Driven Future-View Action Anticipation

This repository predicts a future Ego-Exo4D keystep label from causal past input:

\[
P(a_{t+h}\mid S^{2D}_{1:t}, V^{exo}_{1:t}, h)
\]

The deployed student uses only past exo RGB, tracked 2D skeleton, and the prediction horizon.
Training can additionally use actual future 2D/3D body motion and synchronized future ego RGB as
privileged teachers.

## Research idea

The central hypothesis is that future body motion is useful not only as another action feature,
but as a spatial prior for finding the object that will be manipulated. A global video model can
recognize the current scene, yet it can waste computation on irrelevant pixels or attend to an
object that looks plausible but is unreachable under the predicted motion. This model therefore
uses a coarse-to-fine sequence:

1. infer which body parts will move, when they will move, and where their image-plane paths lead;
2. use those paths to restrict object search to reachable regions of the scene;
3. encode only the variable-scale body and object tubes at higher temporal resolution;
4. compare the resulting future-action embedding with text-derived action prototypes.

This is different from a fixed person crop: the physical region can expand, shrink, or move with
the predicted interaction. It is also different from a learned 278-way classifier: action scores
are cosine similarities in a shared semantic space. The intended paper contribution is the joint
design of multi-timescale skeleton intention, future-path-conditioned object grounding, and
semantic action anticipation, rather than any one off-the-shelf backbone.

### Why each backbone exists

- **Skeleton Transformer:** cheap causal motion reasoning over multiple temporal scales and fine
  anatomical parts.
- **Frozen DINOv2-S:** sparse scene scouting and semantic patch features; it is not the final video
  recognizer.
- **X3D-S by default:** temporal encoding of the two routed local tubes. It is deliberately behind
  a replaceable `local_video_encoder` interface.
- **Action-text prototypes:** fixed semantic targets and scoring vectors. The repository consumes
  precomputed prototypes; it does not require a language model during training or inference.

## Implementation status

Implemented and covered by CPU tests:

- causal multi-scale skeleton encoding, semantic token attention, and anatomical message passing;
- independent part/root future hazards and unclipped future 2D trajectories;
- motion-path-constrained object routing and variable-scale body/object tubes;
- replaceable local-video encoder plus an official pretrained PyTorchVideo X3D-S adapter;
- prototype-only final, skeleton-only, and routed-video semantic objectives;
- future 2D/3D and future-ego privileged teachers, frame-level censoring, and grounding loss;
- Ego-Exo4D keystep parsing, official label mapping, causal-window construction, and pose adapters.

Still required before a real training run:

- a Dataset/DataLoader that joins RGB, tracked past 2D pose, teachers, labels, and masks per sample;
- interaction-object annotations or a documented pseudo-label generator for
  `interaction_object_mask`;
- offline generation of the 278 action-text prototypes;
- the deployment-time person detector, 2D pose estimator, and identity tracker;
- experiment configuration, checkpointing, metrics, and paper ablations.

The repository therefore validates the model/loss/data contracts, but it does not yet claim a
complete reproducible training result on Ego-Exo4D.

## Model flow

```text
Deployment preprocessing
exo RGB -> person detector -> 2D pose -> identity tracking -> [60, 17, 3] skeleton

Past 2D skeleton
 -> 16 multi-scale slices x (10 fine body parts + 1 root-motion unit) = 176 tokens
 -> zero-initialized parent/child anatomical message passing
 -> 6-layer skeleton Transformer
 -> horizon attention refined by cosine similarity between token semantics
 -> Future Transition Decoder
 -> 15 future-time bins x (10 parts + root motion)
 -> unclipped future 2D joint trajectories anchored at the last valid observed joints
 -> horizon-conditioned dynamic body route [60, 10]

4 past exo scout frames -> frozen DINOv2-S patches
past skeleton + scene + horizon -> predicted future-view embedding
future paths of all body parts + future-view similarity -> spatially constrained soft object route

past exo RGB -> variable-scale body tube + object tube -> shared local video encoder
             -> fuse routed tube, skeleton-intention, and horizon features
             -> normalized future-action semantic embedding
             -> cosine similarity with 278 precomputed action-text prototypes
             -> one of 278 official keystep labels (no learned label classifier)

Training only
actual future 3D skeleton -> part-wise first-onset and censoring targets
actual future 2D skeleton -> future image-plane trajectory target
actual future ego RGB     -> frozen DINOv2 semantic target
interaction-object masks  -> soft-router grounding target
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

The Future Transition Decoder predicts an independent discrete hazard for each body part:

```text
future_hazard_logits: [B, 15, 11]
future_onset_probs:   [B, 15, 11]
future_part_activity: [B, 10]
future_root_activity: [B]
future_pose2d:        [B, 15, 17, 2]
future_part_paths:    [B, 15, 10, 2]
```

Hazards are converted to first-onset probabilities with a discrete survival model. The model
fuses each part's activity and activity-gated expected onset into an order-sensitive transition
embedding. That embedding conditions the body router, so two futures with the same active parts
but opposite start order produce different evidence crops. It reaches the semantic output only
through those routed pixels rather than through a direct feature shortcut. The router combines it
with past frame features and the horizon to produce:

```text
frame_part_weights:        [B, 60, 10]
past_body_route_supported: [B, 60]
body_crop_scales:           [B, 60]
object_crop_scales:         [B, 4]
```

These time-varying weights generate the past-body tube. Its physical field of view grows when the
selected parts are spatially dispersed and shrinks when they agree. The object tube similarly uses
local attention spread as its uncertainty-dependent scale. Both variable physical regions are
resampled to the fixed `crop_size` tensor required for batching; `crop_size` therefore does not
mean that the source-image region is fixed. Expected transition phase is supervised from continuous
3D motion rather than a fixed human action-phase label.

## Training-only teachers and loss

For a target action beginning at `s`, the requested future 3D teacher window is
`[s-1.0, s+1.0]`, independent of the prediction horizon. `[s-1.0, s-0.5)` estimates the motion
baseline and onset search begins at `s-0.5`, so preparatory motion before the annotated action
start can be supervised. Horizons shorter than 0.5 seconds are rejected to keep this search
interval out of the student's observation. The safe observed end is clipped at the target action
end or available pose data; the remainder is right-censored rather than padded.

The objective is:

```text
future-action/text semantic CE
+ 0.30 * skeleton-only CE
+ 0.50 * routed local-video semantic CE
+ 0.20 * interaction-object grounding NLL
+ 0.20 * future-ego cosine loss
+ 0.10 * part-wise discrete survival NLL
+ 0.20 * future-2D trajectory loss
+ 0.05 * pairwise part-order loss
+ 0.05 * anatomical parent-child timing loss
+ 0.05 * target-semantic attention alignment/diversity
+ 0.02 * past-body/object/future-pose curvature
```

The transition likelihood begins at the explicit onset-search index and stops at the observed
onset or last valid teacher bin; the earlier baseline estimates the motion threshold only. Parts
without enough valid 3D context are masked out. Short, bounded joint gaps are explicitly
interpolated on the raw teacher timeline. The first remaining invalid raw frame then
right-censors that part before any time binning, and a bin is supervised only when all source
frames assigned to it are valid. Later frames cannot resume supervision across a gap. Source
frames and onset events share the same frame-to-bin map, so an event cannot land in an unobserved
bin.
At the manual EgoPose rate of 10 FPS, the half-second baseline contains five samples and four
velocity intervals; the minimum baseline requirement scales with FPS so these intervals remain
eligible for supervision.
The view teacher uses per-sample cosine loss, so batch size one still produces a gradient. Scout
tokens carry their relative observation timestamps, so their temporal order is identifiable.
Object routing forms a weighted soft union of Gaussian corridors around every predicted future
part path; cumulative onset probability controls when each path matters. It then selects the local
centroid around the strongest visual mode. The paths are never averaged into one midpoint, so two
plausible left/right interactions remain two modes. A straight-through global soft centroid
supplies backward gradients to every patch, including candidates outside the selected local mode.
Its attention must also place probability mass inside the supplied interaction-object mask.
The routed local-video branch has its own action-prototype loss, so neither routing nor local
video features can be bypassed by the full fusion branch. Semantic token attention is aligned to
target-prototype similarity and regularized against identical token semantics.

## Input contract

```python
model = SkeletonFutureAnticipator(
    scene_encoder=scene,
    local_video_encoder=local_video,
    class_text_embeddings=class_text_embeddings,  # [278, semantic_dim]
)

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
    future_pose3d_boundary_index=boundary_index,  # action-start frame in teacher
    future_pose3d_search_start_index=search_start_index,
    future_pose2d=future_pose2d,     # training-only [B, T_teacher, 17, 2]
    future_pose2d_valid=valid2d,     # optional [B, T_teacher, 17]
    future_pose2d_search_start_index=search_start_index,
    interaction_object_mask=interaction_object_mask,  # [B, scout_frames, scene_patches]
)
```

`semantic_embedding` is L2-normalized and trained by cosine-similarity classification against
the action-text prototypes. Encode one or more descriptions per class once and average their text
embeddings into one prototype. Pass the fixed tensor to the model once at construction; it is
normalized and stored as a non-trainable buffer. The text encoder is not part of this model or its
runtime dependencies. Both the full model and skeleton-only branch use the same semantic space,
so there is no parallel learned classifier that can bypass it.

Set `SkeletonFutureLoss(teacher_fps=pose_fps)` to the actual 3D teacher sampling rate; use 10 FPS
for the manual EgoPose adapter. Velocity thresholds are expressed in normalized body scales per
second. Teacher joint interpolation is bounded by `max_joint_gap_seconds=0.1`, and root
interpolation is independently bounded by `max_root_gap_seconds=0.2`.

With the default non-zero grounding weight, `interaction_object_mask` is required and must mark at
least one candidate patch for every routed scout frame. It should come from interaction-object
annotations or a documented pseudo-label generator. The current model/loss contract enforces this
requirement, but the real Ego-Exo4D adapter does not yet generate these masks automatically.

`tracked_pose[..., :2]` must be in `[-1, 1]` in the exo frame coordinate system used by
`grid_sample`. Non-finite coordinates and confidence below `min_pose_confidence` are masked before
motion computation; finite, confident coordinates outside this range are rejected. Consecutive
frames must belong to the same target person. A sequence with no valid skeleton frame is rejected
rather than silently routing to the image centre. If more than 60 pose frames are supplied, only
the most recent configured observation window is used; `exo_video` must cover that same time
interval even when RGB is temporally subsampled. Floating inputs are cast to the model parameter
dtype after range and finiteness validation.

Raw `step_unique_id` values are not class indices. The annotation loader requires the official
`label_mapping.csv` when processed `label_id` values are absent, and manifest construction fails
loudly if an unmapped sample reaches it.

For a clipped pose-teacher window, use `build_teacher_timeline(window, fps=pose_fps)`. Load or pad
2D and 3D pose on its returned fixed timestamp axis, combine `timeline.valid` with per-joint
validity, and pass the masks with the corresponding teacher tensors. Pass
`timeline.search_start_index` to both trajectory and onset losses and
`timeline.boundary_index` to the 3D onset loss; this separates baseline, pre-action onset search,
and post-boundary motion without stretching a censored suffix. Use `timestamp_to_frame` for the
same deterministic half-up timestamp mapping used by the audit.

## Backbones and downloads

No import downloads data or weights. Official X3D-S loading is an explicit call:

```python
from htpn import (
    DINOv2Encoder,
    SkeletonFutureAnticipator,
    X3DFeatureEncoder,
)

scene = DINOv2Encoder(already_loaded_dinov2_vits14)
local_video = X3DFeatureEncoder.load_pretrained_x3d_s(output_dim=256, input_fps=15)
model = SkeletonFutureAnticipator(
    scene_encoder=scene,
    local_video_encoder=local_video,
    class_text_embeddings=class_text_embeddings,
)
```

`local_video_encoder` is a replaceable boundary, not an X3D-specific dependency. Any `nn.Module`
that owns its preprocessing and maps routed `[N, 3, T, H, W]` tubes to
`[N, config.video_dim]` features can replace `X3DFeatureEncoder` without changing the router,
fusion, loss, or dataset code. DINOv2-S is frozen by default; the selected local encoder remains
trainable. The official adapter converts the model's 30 FPS x 6 sampling contract to the actual
input FPS (for example, stride 3 at 15 FPS), takes the most recent 13 frames, resizes to
182 x 182, applies the X3D mean/std contract (0.45/0.225), removes the classifier, and projects
the 2048-dimensional pooled feature to `video_dim`. Tiny backbones exist only inside tests.
Dataset download commands are isolated in
[`download_subset.sh`](experiments/ego_exo4d_probe/download_subset.sh) and default to a dry run.

## Installation

Python 3.12 and Conda are the supported setup. On a new machine:

```bash
git clone https://github.com/wnqcrwh/skeleton-future-anticipation.git
cd skeleton-future-anticipation

conda create -n skeleton-future-anticipation python=3.12 pip -y
conda activate skeleton-future-anticipation

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

`requirements.txt` includes the runtime, official X3D-S implementation, Ego-Exo4D download tools,
and test tools. PyTorchVideo is pinned to the Git commit tested with this Python 3.12 setup so two
machines do not silently receive different implementations. Installing the project editable with
`--no-deps` prevents pip from resolving the same dependencies a second time.

For an NVIDIA machine, install the PyTorch and torchvision builds matching that machine's CUDA
from the [official PyTorch selector](https://pytorch.org/get-started/locally/) before installing
the requirements. Pip will keep a compatible installed build. CPU is covered by the repository
tests. CUDA and Apple MPS use ordinary PyTorch device placement with no hard-coded CUDA path, but
should still receive a smoke test on the target machine. CPU and MPS are suitable for tests and
small forwards; full X3D-S training will be much slower than CUDA.

Verify the exact environment:

```bash
python -c "import sys, torch, torchvision, pytorchvideo; print(sys.version); print(torch.__version__, torchvision.__version__, pytorchvideo.__version__)"
python -m ruff check src tests
python -m pytest -q
```

The first explicit call to `X3DFeatureEncoder.load_pretrained_x3d_s(...)` downloads the roughly
30 MB Kinetics-400 checkpoint into the normal PyTorch cache. Imports and tests do not download it.

## Usage guide

### 1. Select a device

```python
import torch

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
```

Move the model and every tensor in one batch to the same device. The loss creates its internal
tensors on the output device, so no CUDA-only code path is required.

### 2. Prepare semantic prototypes

Create one or more natural-language descriptions for every official keystep, encode them offline
with one fixed text encoder, average descriptions belonging to the same class, and save a tensor
with shape `[278, semantic_dim]`. Keep the official contiguous `label_id` order. The model validates
the shape, rejects zero vectors, normalizes the prototypes, and stores them as a non-trainable
buffer. Do not use raw `step_unique_id` values as class indices.

```python
class_text_embeddings = torch.load(
    "artifacts/action_text_prototypes.pt",
    map_location="cpu",
    weights_only=True,
)  # [278, semantic_dim]
```

The text encoder choice is an experiment decision and is intentionally not hidden inside the model.
Record its name, checkpoint, prompt template, and aggregation rule for reproducibility.

### 3. Construct the model

```python
from htpn import (
    DINOv2Encoder,
    SkeletonFutureAnticipator,
    SkeletonFutureLoss,
    X3DFeatureEncoder,
)

# Online example; use a local/cached checkpoint on an offline machine.
dinov2_vits14 = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
scene_encoder = DINOv2Encoder(dinov2_vits14)
local_video_encoder = X3DFeatureEncoder.load_pretrained_x3d_s(
    output_dim=256,
    input_fps=15,  # actual FPS of frames stored in exo_video
)

model = SkeletonFutureAnticipator(
    scene_encoder=scene_encoder,
    local_video_encoder=local_video_encoder,
    class_text_embeddings=class_text_embeddings,
).to(device)
criterion = SkeletonFutureLoss().to(device)
```

Loading DINOv2 is left explicit for the same reason as the text encoder: environments may use a
local checkpoint, Torch Hub cache, or a different compatible scene encoder. For offline machines,
populate the model caches first or pass already-loaded backbones.

### 4. Build one training batch

The essential shapes are:

| Tensor | Shape | Used at inference? |
|---|---|---|
| past exo RGB | `[B, T_video, 3, H, W]` | yes |
| tracked past 2D pose | `[B, T_pose>=60, 17, 3]` | yes |
| prediction horizon | `[B]` | yes |
| official contiguous label | `[B]` | training/evaluation |
| future 2D pose and validity | `[B, T_teacher, 17, 2]`, `[B, T_teacher, 17]` | training only |
| future 3D pose and validity | `[B, T_teacher, 17, 3]`, `[B, T_teacher, 17]` | training only |
| future ego RGB and validity | `[B, T_future, 3, H, W]`, `[B, T_future]` | training only |
| interaction-object mask | `[B, scout_frames, scene_patches]` | training only |

RGB must be floating point in `[0, 1]`. Past 2D coordinates use normalized exo-frame coordinates
in `[-1, 1]`; the third channel is confidence/validity. All past frames in one sample must track the
same person. Future 2D predictions are intentionally allowed to leave `[-1, 1]` so the trajectory
head keeps gradients at the image boundary.

### 5. Forward, loss, and inference

The full forward/loss signature is shown in [Input contract](#input-contract). A normal training
step is standard PyTorch:

```python
model.train()
optimizer.zero_grad(set_to_none=True)
outputs = model(exo_video, tracked_pose, horizon, future_ego_video, future_ego_valid)
losses = criterion(
    outputs,
    labels,
    future_pose3d=future_pose3d,
    future_pose3d_valid=future_pose3d_valid,
    future_pose3d_boundary_index=boundary_index,
    future_pose3d_search_start_index=search_start_index,
    future_pose2d=future_pose2d,
    future_pose2d_valid=future_pose2d_valid,
    future_pose2d_search_start_index=search_start_index,
    interaction_object_mask=interaction_object_mask,
)
losses["loss"].backward()
optimizer.step()
```

At inference, omit every future teacher and choose the largest prototype similarity:

```python
model.eval()
with torch.no_grad():
    outputs = model(exo_video, tracked_pose, horizon)
    predicted_label_id = outputs["logits"].argmax(dim=-1)
```

### 6. Download only the required Ego-Exo4D subset

The guarded downloader performs a dry run unless `RUN_DOWNLOAD=1` is set. Download annotations and
metadata first, audit usable windows, then fetch only selected 448p takes:

```bash
bash experiments/ego_exo4d_probe/download_subset.sh

RUN_DOWNLOAD=1 MODE=metadata \
  EGOEXO_OUT=/path/to/ego_exo4d \
  bash experiments/ego_exo4d_probe/download_subset.sh

RUN_DOWNLOAD=1 MODE=subset \
  TAKE_UIDS="take_uid_1 take_uid_2" \
  EGOEXO_OUT=/path/to/ego_exo4d \
  bash experiments/ego_exo4d_probe/download_subset.sh
```

Do not download the full multi-terabyte release for initial development. See
[`experiments/ego_exo4d_probe/README.md`](experiments/ego_exo4d_probe/README.md) for the metadata and
pose-coverage audit command.

## Validation coverage

The CPU tests verify pre-action and wrist-to-elbow-to-head onset order, static-noise rejection,
smoothed global root motion, hierarchy/root gradients, hazard censoring, non-finite confidence,
masked future-view padding, missing-frame route interpolation, frame-level right-censored teacher
windows, bounded root and crop gaps, rejection of single-joint root supervision, multi-path object
routing without midpoint collapse, object-mask grounding, routed-branch gradients,
semantic-attention anti-collapse, prototype-only scoring, unclipped future 2D trajectories and
pose-head gradients, scene timestamp sensitivity, causal windows, fixed-joint 3D supervision,
joint-level EgoPose coverage, the official X3D-S input/feature contract, and official label mapping
behavior.

## Repository layout

```text
src/htpn/config.py          dimensions and multi-scale slices
src/htpn/parts.py           fine COCO-17 anatomical partition
src/htpn/model.py           skeleton student, transition/view predictors, routers, tubes
src/htpn/losses.py          future 2D/3D target generators and complete objective
src/htpn/ego_exo4d.py       labels, causal windows, take streams, and real 2D/3D pose adapters
src/htpn/temporal.py        shared missing-frame interpolation
experiments/ego_exo4d_probe metadata audit and guarded download command
tests/                      CPU-only causality, order, gradient, and routing tests
```

The EgoPose adapter maps named joints, missing values, camera coordinates, and fixed teacher
timelines into the tensor contract above. Remaining real-data work is the training
Dataset/DataLoader and the deployment-time detector/tracker that supplies continuous past 2D pose.
