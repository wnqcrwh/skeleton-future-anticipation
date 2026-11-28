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
the predicted interaction. It is also different from a learned fixed-vocabulary classifier: action scores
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
- soft multi-positive prototype contrast for the predicted query and every temporal scale;
- Ego-Exo4D keystep parsing, observed-training label mapping, causal-window construction, and
  pose adapters;
- a Dataset/DataLoader contract that joins RGB, tracked pose, future teachers, labels, and masks;
- fixed, reproducible action-text prototype generation;
- optional confidence-weighted object pseudo labels filtered by brightness/scale consistency;
- strict, versioned prototype/object-target artifacts tied to the exact label mapping;
- a train/validation entry point with data preflight, optimizer groups, metrics, reproducible
  checkpoints, and resume.

Still required before a real training run:

- selected videos/pose annotations and a generated prototype artifact;
- if grounding is enabled, curated class-to-object prompts and manually audited object targets for
  the selected takes;
- the deployment-time person detector, 2D pose estimator, and identity tracker;
- full-scale experiments and paper ablations.

The repository now provides a runnable experiment pipeline, but it does not claim a reproduced
full-scale Ego-Exo4D result until the real data audit and experiments are complete.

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
             -> cosine similarity with N precomputed action-text prototypes
             -> one of N training-observed keystep labels (no learned label classifier)

Training only
actual future 3D skeleton -> part-wise first-onset and censoring targets
actual future 2D skeleton -> future image-plane trajectory target
actual future ego RGB     -> frozen DINOv2 semantic target
interaction-object masks  -> soft-router grounding target
```

This is an Ego-Exo4D-derived anticipation protocol, not the official trimmed-clip recognition
protocol. It builds its vocabulary from labels observed in the public training split and uses the
published train/validation splits while
constructing half-open causal windows `[s-h-L, s-h)` that end `h` seconds before the target
keystep. The teacher onset search starts at `s-0.5`, so the minimum-horizon student and teacher
never consume the same frame. At sampling rate `fps`, the final observation timestamp is
`s-h-1/fps`; the excluded boundary `s-h` is never decoded.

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
+ 0.20 * interaction-object region/mode grounding
+ 0.20 * future-ego cosine loss
+ 0.10 * part-wise discrete survival NLL
+ 0.20 * future-2D trajectory loss
+ 0.05 * pairwise part-order loss
+ 0.05 * anatomical parent-child timing loss
+ 0.05 * soft query/scale prototype contrast and low-threshold attention coverage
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
Its final pre-softmax logits must place probability mass inside the supplied interaction-object
mask, while a small mode margin requires the selected peak to lie inside that region. Invisible or
unreliably detected frames are excluded by `interaction_object_valid`. For optional offline pseudo
labels, each accepted box receives `minimum perturbation confidence x worst perturbation IoU`
after mild brightness and geometric scale changes. Scores below the configured threshold are
discarded, while the remaining score weights that frame's grounding loss.
The routed local-video branch has its own action-prototype loss, so neither routing nor local
video features can be bypassed by the full fusion branch. The predicted semantic query and each
short/medium/long semantic view match a soft distribution over the fixed text prototypes, so
semantically close actions are pulled together without treating every different label as an equal
negative. Low entropy floors prevent extreme temporal-region or scale-attention collapse.

## Input contract

```python
model = SkeletonFutureAnticipator(
    scene_encoder=scene,
    local_video_encoder=local_video,
    class_text_embeddings=class_text_embeddings,  # [num_classes, semantic_dim]
)

outputs = model(
    exo_video,  # [B, T_video, 3, H, W], RGB in [0, 1]
    tracked_pose,  # [B, T>=60, 17, 3], most recent 60 frames are used
    horizon,  # [B], seconds before target action
    future_ego_video,  # optional training-only [B, T_future, 3, H, W]
    future_ego_valid,  # optional training-only [B, T_future] padding mask
)

losses = criterion(
    outputs,
    action_labels,  # contiguous experiment label_id in [0, num_classes)
    future_pose3d=future_pose3d,  # training-only [B, T_teacher, 17, 3]
    future_pose3d_valid=valid3d,  # optional [B, T_teacher, 17]
    future_pose3d_boundary_index=boundary_index,  # action-start frame in teacher
    future_pose3d_search_start_index=search_start_index,
    future_pose2d=future_pose2d,  # training-only [B, T_teacher, 17, 2]
    future_pose2d_valid=valid2d,  # optional [B, T_teacher, 17]
    future_pose2d_search_start_index=search_start_index,
    interaction_object_mask=interaction_object_mask,  # [B, scout_frames, grid_h, grid_w]
    interaction_object_valid=interaction_object_valid,  # bool [B, scout_frames]
    interaction_object_confidence=interaction_object_confidence,  # float [B, scout_frames]
)
```

`semantic_embedding` is L2-normalized and trained by cosine-similarity classification against
the action-text prototypes. Encode one or more descriptions per class once and average their text
embeddings into one prototype. Pass the fixed tensor to the model once at construction; it is
normalized and stored as a non-trainable buffer. The text encoder is used only by the preparation
command, not by the model forward pass, training loop, or inference. Both the full model and
skeleton-only branch use the same semantic space, so there is no parallel learned classifier that
can bypass it.

The horizon-conditioned skeleton encoder predicts its semantic query without using the target
label. That query refines token attention by cosine similarity at both training and inference.
The label is used only to build a soft distribution over the fixed text prototypes: semantically
similar actions are pulled closer and unrelated actions are pushed away for the query and each
temporal scale. Low time-region and scale-entropy floors prevent attention from remaining entirely
inside one recent interval or one scale without prescribing an attention target or forcing uniform
attention. Scale prototype losses are weighted by their actual attention mass.

Set `SkeletonFutureLoss(teacher_fps=pose_fps)` to the actual 3D teacher sampling rate; use 10 FPS
for the manual EgoPose adapter. Velocity thresholds are expressed in normalized body scales per
second. Teacher joint interpolation is bounded by `max_joint_gap_seconds=0.1`, and root
interpolation is independently bounded by `max_root_gap_seconds=0.2`.

The training command defaults `--grounding-weight` to zero, so a first smoke test needs no object
artifact. With a positive grounding weight, `interaction_object_mask`,
`interaction_object_valid`, and `interaction_object_confidence` are required. Valid frames need at
least one positive patch and confidence in `(0,1]`; rejected frames use an all-zero mask and zero
confidence. The loss reports `grounding_valid_count`, weights valid frames by confidence, uses
stable log-space region probability, and remains a differentiable finite zero when a whole batch
has no valid grounding frame.

`tracked_pose[..., :2]` must be in `[-1, 1]` in the exo frame coordinate system used by
`grid_sample`. Non-finite coordinates and confidence below `min_pose_confidence` are masked before
motion computation; finite, confident coordinates outside this range are rejected. Consecutive
frames must belong to the same target person. A sequence with no valid skeleton frame is rejected
rather than silently routing to the image centre. If more than 60 pose frames are supplied, only
the most recent configured observation window is used; `exo_video` must cover that same time
interval even when RGB is temporally subsampled. Floating inputs are cast to the model parameter
dtype after range and finiteness validation.

Raw `step_unique_id` values are not class indices. `prepare.py label-mapping` assigns deterministic
contiguous IDs to every class observed in the training annotations; validation-only classes are
filtered because the model cannot learn them. The loader rejects duplicate or non-contiguous IDs.
Manifest/Dataset construction fails loudly if a retained sample, mapping, prototype row, and model
class disagree.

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
from skeleton_future_anticipation import (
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

# Formal training host: fixed CUDA 12.8 stack
python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

`requirements.txt` includes the runtime, official X3D-S implementation, Ego-Exo4D download tools,
and test tools. PyTorchVideo is pinned to the Git commit tested with this Python 3.12 setup so two
machines do not silently receive different implementations. Installing the project editable with
`--no-deps` prevents pip from resolving the same dependencies a second time.

The formal training machine is fixed to CUDA 12.8. Its tested target stack is Python 3.12,
PyTorch `2.8.0`, torchvision `0.23.0`, and the official `cu128` wheels. These versions are pinned
identically in both dependency files. On CPU or Apple Silicon, omit the explicit CUDA-wheel
command and let `requirements.txt` install the platform wheels. CUDA and Apple MPS use ordinary
PyTorch device placement with no hard-coded CUDA path. CPU and MPS are suitable for tests and
small forwards; full X3D-S training will be much slower than CUDA.

DINOv2 remains loaded from its pinned revision through `torch.hub`; do not install the DINOv2
repository's own `requirements.txt`, because it must not override this project's PyTorch stack.

Verify the exact environment:

```bash
python -c "import sys, torch, torchvision, pytorchvideo, av, transformers, ego4d; print(sys.version); print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.is_available(), pytorchvideo.__version__, av.__version__, transformers.__version__)"
python -m ruff check src tests
python -m pytest -q
```

The first explicit call to `X3DFeatureEncoder.load_pretrained_x3d_s(...)` downloads the roughly
30 MB Kinetics-400 checkpoint into the normal PyTorch cache. Imports and tests do not download it.

### AutoDL RTX 5090 image layout

On the current AutoDL image, keep portable code and the installed Python environment on the 30 GB
system disk, and all growing files on the 150 GB data disk:

```text
/root/sfa/repo                         code; included when the system image is saved
/root/miniconda3                       Python environment; included in the system image
/root/autodl-tmp/sfa/data              downloaded datasets
/root/autodl-tmp/sfa/artifacts         manifests, prototypes, tracker outputs
/root/autodl-tmp/sfa/runs              checkpoints and metrics
/root/autodl-tmp/sfa/cache             pip, Torch and Hugging Face caches
```

The tracked, non-secret [`deploy/autodl.env`](deploy/autodl.env) is the single path configuration.
Install and verify the complete environment with:

```bash
cd /root/sfa/repo
bash deploy/setup_autodl.sh
set -a; source deploy/autodl.env; set +a
```

The training and preparation CLIs then use `EGOEXO_DATA_ROOT`, `SFA_ARTIFACTS_DIR`, and
`SFA_RUNS_DIR` as their defaults. To make the Lab22 Python pipeline load the same file directly,
set `SFA_ENV_FILE=/root/sfa/repo/deploy/autodl.env`. Keep `LAB22_API_KEY` outside the repository and
outside the saved image; export it only in the active shell when a download is required.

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

Complete the two-stage candidate/pose/RGB protocol in section 8, then generate one fixed semantic
target per final usable class:

```bash
python prepare.py prototypes \
  --label-mapping artifacts/final_label_mapping.csv \
  --output artifacts/action_text_prototypes.pt \
  --device cuda

python prepare.py prototype-audit \
  --label-mapping artifacts/final_label_mapping.csv \
  --prototypes artifacts/action_text_prototypes.pt \
  --train-annotations /path/to/annotations/keystep_train.json \
  --train-usable-manifest artifacts/final_train_usable_annotations.json \
  --output artifacts/prototype_collision_audit.json
```

The command uses the pinned `sentence-transformers/all-mpnet-base-v2` revision and prompt template
`a person will {action}`. It saves the model revision, pooling rule, prompt, class count, and output
dimension beside the tensor, plus the SHA-256 of the label mapping. Training rejects legacy raw
tensors, incomplete metadata, or a prototype generated from a different mapping.

The final mapping is derived from train-only annotations that pass all four causal RGB+pose
horizons, ordered by `step_unique_id`, and records source hashes and thresholds. Its class count is
data-dependent; no fixed vocabulary size is preserved. Validation-only and unusable labels are
filtered. An explicit experiment mapping always overrides any source benchmark `label_id`, and
formal training rejects exactly duplicated prototype rows. Run the collision audit before
considering a scenario-conditioned prototype bank.

### 3. Construct the model

```python
from skeleton_future_anticipation import (
    DINOv2Encoder,
    SkeletonFutureAnticipator,
    SkeletonFutureLoss,
    X3DFeatureEncoder,
)

# Pin a full Git commit; use the same commit in a local clone on an offline machine.
dinov2_revision = "<40-character DINOv2 Git commit>"
dinov2_vits14 = torch.hub.load(
    f"facebookresearch/dinov2:{dinov2_revision}",
    "dinov2_vits14",
)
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

Training requires a full DINOv2 Git commit through `--dinov2-revision`. GitHub loads use that exact
commit; `--dinov2-source local` verifies that the local repository's `HEAD` is the same commit.

### 4. Prepare optional object targets

Skip this section for the first smoke test. To enable object grounding, first make a reviewed JSON
mapping from official `label_id` to likely manipulated objects; do not infer nouns blindly from the
keystep text:

```json
{
  "0": ["cup", "cabinet"],
  "1": ["screwdriver"]
}
```

Generate targets for a small audited subset:

```bash
python prepare.py interaction-targets \
  --data-root /path/to/ego_exo4d \
  --takes /path/to/ego_exo4d/takes.json \
  --annotations /path/to/keystep_segment_train.json \
  --label-mapping artifacts/final_label_mapping.csv \
  --usable-manifest artifacts/final_train_usable_annotations.json \
  --split train \
  --object-prompts artifacts/object_prompts.json \
  --output artifacts/train_interaction_targets.pt \
  --preview-dir artifacts/interaction_preview \
  --max-samples 500 \
  --device cuda
```

For each scout frame, Grounding DINO runs on the same `448x784` undistorted, letterboxed exo canvas
seen by the model, plus a darker frame and a genuinely downscaled frame placed in that canvas.
Scaled detections are mapped back before matching.
A base box is matched by IoU across both perturbations. Its final score is the minimum detector
confidence across the three views multiplied by the worst IoU. A box is rejected unless its worst
IoU reaches the default `0.5`; the final default `0.35` threshold then rejects weak results.

Overlapping boxes remain separate soft evidence on the DINO patch grid: each patch receives the
largest confidence of any overlapping box. The loss preserves absolute reliability, so a `0.4`
teacher contributes less gradient than the same geometry at `0.9`. Inspect preview images before
scaling up. SAM2 is intentionally absent because coarse audited boxes are enough for this patch
target. Grounding DINO is used only during preparation, not training or inference.

`--max-samples` counts complete annotations (four targets each), never individual horizons. The
artifact records detector thresholds/revisions, perturbations, prompt, mapping, annotation and
`takes.json` hashes, timing, grid contract, and horizons. `--resume` refuses to append when any
setting or source file differs. Old flat-mask or unversioned artifacts are incompatible and must be
regenerated. Interaction targets use format version 3; usable manifests use version 2. Both bind the
exact `SpatialFrameContract`, so pre-spatial-contract artifacts are rejected rather than reused.
A partial artifact is allowed: missing samples receive an all-invalid grounding target
while the available samples still provide supervision.

### 5. Build one training batch

The real Dataset performs causal video decoding and joins every teacher tensor:

```python
from torch.utils.data import DataLoader
from skeleton_future_anticipation import (
    EgoExo4DAnticipationDataset,
    load_interaction_target_artifact,
)

interaction_targets = None
# interaction_targets, _ = load_interaction_target_artifact("artifacts/train_interaction_targets.pt")

dataset = EgoExo4DAnticipationDataset(
    samples,
    label_mapping=label_mapping,
    class_text_embeddings=class_text_embeddings,
    num_classes=len(label_mapping),
    interaction_targets=interaction_targets,
    observation_frames=60,
    model_fps=15,
    teacher_fps=10,
    scout_frames=4,
)
loader = DataLoader(dataset, batch_size=2, num_workers=4)
```

The essential shapes are:

| Tensor | Shape | Used at inference? |
|---|---|---|
| annotation key | `B` strings | metadata |
| past exo RGB | `[B, 4, T_video, 3, H, W]` | yes |
| tracked past 2D pose | `[B, 4, T_pose>=60, 17, 3]` | yes |
| prediction horizons | `[B, 4]`, fixed `.5/1/2/4` | yes |
| contiguous experiment label | `[B]` | training/evaluation |
| future 2D pose and validity | `[B, 4, T_teacher, 17, 2]`, `[B, 4, T_teacher, 17]` | training only |
| future 3D pose and validity | `[B, 4, T_teacher, 17, 3]`, `[B, 4, T_teacher, 17]` | training only |
| future ego RGB and validity | `[B, 4, T_future, 3, H, W]`, `[B, 4, T_future]` | training only |
| interaction-object mask | `[B, 4, scout_frames, grid_h, grid_w]` | training only |
| interaction visibility/confidence | `[B, 4, scout_frames]` | training only |

RGB must be floating point in `[0, 1]`. Past 2D coordinates use normalized exo-frame coordinates
in `[-1, 1]`; the third channel is confidence/validity. All past frames in one sample must track the
same person. Future 2D predictions are intentionally allowed to leave `[-1, 1]` so the trajectory
head keeps gradients at the image boundary.

### 6. Forward, loss, and inference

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
    interaction_object_valid=interaction_object_valid,
    interaction_object_confidence=interaction_object_confidence,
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

### 7. Run a smoke training experiment

Start with a few dozen complete samples and no object targets. This verifies real video decoding,
pose alignment, both pretrained backbones, forward/backward, validation, and checkpoints before a
large download:

```bash
python train.py \
  --data-root /path/to/ego_exo4d \
  --takes /path/to/ego_exo4d/takes.json \
  --label-mapping artifacts/final_label_mapping.csv \
  --train-annotations /path/to/annotations/keystep_train.json \
  --val-annotations /path/to/annotations/keystep_val.json \
  --train-usable-manifest artifacts/final_train_usable_annotations.json \
  --val-usable-manifest artifacts/final_val_usable_annotations.json \
  --train-body-pose-dir /path/to/ego_pose/train/body/annotation \
  --train-camera-pose-dir /path/to/ego_pose/train/camera_pose \
  --val-body-pose-dir /path/to/ego_pose/val/body/annotation \
  --val-camera-pose-dir /path/to/ego_pose/val/camera_pose \
  --prototypes artifacts/action_text_prototypes.pt \
  --dinov2-revision <40-character-DINOv2-git-commit> \
  --output-dir runs/smoke \
  --limit-train-samples 32 \
  --limit-val-samples 32 \
  --epochs 2 \
  --annotations-per-gpu 1 \
  --train-sampling sqrt-balanced \
  --grounding-weight 0 \
  --hand-refinement rgb-forecast \
  --device cuda
```

Each Dataset item is one keystep annotation containing the fixed ordered horizons
`[0.5, 1.0, 2.0, 4.0]`. Formal training consumes the frozen train and validation manifests; it does
not rerun preflight or silently change sample identity. It verifies the manifest source hashes and
the complete pose/RGB preflight contract against the final mapping, then fails if any frozen entry
can no longer be materialized. `--limit-*-samples` is a smoke-only truncation after that check.

Formal training stops before loading the backbones unless every mapped class still has at least the
minimum frozen annotation count recorded by final mapping. Limited smoke runs warn and report their
partial class coverage instead. Training uses square-root inverse-frequency sampling by default: a class with four times
as many usable annotations is sampled twice as often, rather than four times as often. Use
`--train-sampling natural` only for the recorded natural-frequency ablation.

The command uses AdamW with separate main/X3D learning rates, cosine scheduling, gradient clipping,
Top-1, Top-5, class-mean recall, `latest.pt`, `best.pt`, and `config.json`. Checkpoints also store CPU,
CUDA (when present), Apple MPS (when present), and Python random state. To resume, repeat the same
training contract and add `--resume runs/smoke/latest.pt`; hashes prevent silently switching the
mapping, prototypes, or interaction targets, while filesystem paths may differ on another machine.
To train with audited object targets, also add:

```bash
--train-interaction-targets artifacts/train_interaction_targets.pt \
--grounding-weight 0.2
```

`--ddp auto` is the default: two or more visible CUDA devices are launched locally, one CUDA device
runs singly, and CPU/MPS stay single-process. `--ddp on` requires at least two visible CUDA devices;
`--ddp off` forces a single process and is rejected inside `torchrun`. External `torchrun` launches
remain supported. Square-root balancing uses replacement; `natural` uses one deterministic global
no-replacement permutation, truncates to complete global batches, and gives ranks disjoint shards.
Model initialization uses the same seed on every rank, validation is strided without duplicate
padding, masked losses use global valid counts, and only rank 0 writes files.

### 8. Download only the required Ego-Exo4D subset

The guarded downloader performs a dry run unless `RUN_DOWNLOAD=1` is set. Download annotations and
metadata first, build the training-observed mapping, then let the repository select takes using the same
observation-pose preflight as training:

```bash
bash experiments/ego_exo4d_probe/download_subset.sh

RUN_DOWNLOAD=1 MODE=metadata \
  EGOEXO_OUT=/path/to/ego_exo4d \
  bash experiments/ego_exo4d_probe/download_subset.sh

python prepare.py label-mapping \
  --train-annotations /path/to/ego_exo4d/annotations/keystep_train.json \
  --output artifacts/candidate_label_mapping.csv \
  --min-count 10

python prepare.py select-takes \
  --data-root /path/to/ego_exo4d \
  --label-mapping artifacts/candidate_label_mapping.csv \
  --output-dir artifacts

RUN_DOWNLOAD=1 MODE=subset \
  TAKE_UIDS="$(tr '\n' ' ' < artifacts/candidate_take_uids.txt)" \
  EGOEXO_OUT=/path/to/ego_exo4d \
  bash experiments/ego_exo4d_probe/download_subset.sh

python prepare.py spatial-overlay-audit \
  --data-root /path/to/ego_exo4d \
  --takes /path/to/ego_exo4d/takes.json \
  --split train \
  --output-dir artifacts/spatial_overlay \
  --max-frames 50

RUN_DOWNLOAD=1 MODE=subset \
  TAKE_UIDS="$(tr '\n' ' ' < artifacts/val_candidate_take_uids.txt)" \
  EGOEXO_OUT=/path/to/ego_exo4d \
  bash experiments/ego_exo4d_probe/download_subset.sh

python prepare.py final-mapping \
  --data-root /path/to/ego_exo4d \
  --takes /path/to/ego_exo4d/takes.json \
  --candidate-label-mapping artifacts/candidate_label_mapping.csv \
  --train-annotations /path/to/ego_exo4d/annotations/keystep_train.json \
  --train-body-pose-dir /path/to/ego_pose/train/body/annotation \
  --train-camera-pose-dir /path/to/ego_pose/train/camera_pose \
  --output artifacts/final_label_mapping.csv

python prepare.py validation-manifest \
  --data-root /path/to/ego_exo4d \
  --takes /path/to/ego_exo4d/takes.json \
  --label-mapping artifacts/final_label_mapping.csv \
  --val-annotations /path/to/ego_exo4d/annotations/keystep_val.json \
  --val-body-pose-dir /path/to/ego_pose/val/body/annotation \
  --val-camera-pose-dir /path/to/ego_pose/val/camera_pose \
  --output artifacts/final_val_usable_annotations.json
```

`select-takes` needs only `takes.json`, keystep annotations, body-pose JSON, and camera-pose JSON;
it runs before video download. It writes `candidate_take_uids.txt`, pose quality audit/summary files,
and pose-qualified class statistics. `final-mapping` then decodes every exact causal RGB timestamp
for all four horizons, creates the only mapping accepted by training, and writes
`final_train_usable_annotations.json`. `validation-manifest` applies that exact train-owned contract
and mapping to validation without changing the class vocabulary. The defaults require 75%
observation-frame coverage and 50% joint coverage; part-aware mode uses only its explicit audited
part thresholds. Subset download also fetches `take_trajectory`; formal preparation aborts if the
capture-level `trajectory/gopro_calibs.csv`, exo RGB, body pose, or camera pose is missing or corrupt.

The fixed spatial contract is `frame_space=undistorted_exo`, output `448x784`, deterministic
aspect-preserving letterbox, normalized coordinates `[-1,1]` using `(W-1,H-1)`, and OpenCV fisheye
undistortion balance `0.8`. Run `spatial-overlay-audit` and manually approve the generated real-frame
overlays before training. HandPose remains an optional, not-yet-implemented teacher; its absence
must not remove an annotation. Checkpoints created before this spatial contract are debug-only.
Do not download the full multi-terabyte release for initial development. See
[`experiments/ego_exo4d_probe/README.md`](experiments/ego_exo4d_probe/README.md) for the metadata and
pose-coverage audit command.

## Validation coverage

The CPU tests verify pre-action and wrist-to-elbow-to-head onset order, static-noise rejection,
smoothed global root motion, hierarchy/root gradients, hazard censoring, non-finite confidence,
masked future-view padding, missing-frame route interpolation, frame-level right-censored teacher
windows, bounded root and crop gaps, rejection of single-joint root supervision, multi-path object
routing without midpoint collapse, object-mask grounding, routed-branch gradients,
tiny-probability grounding gradients, peak-inside-mask routing, invisible-frame masking, soft
query/scale prototype contrast, attention-collapse penalties, prototype-only scoring, unbounded
future 2D offsets and pose-head
gradients, scene timestamp sensitivity, causal windows, fixed-joint 3D supervision, joint-level
EgoPose coverage, the official X3D-S input/feature contract, contiguous observed-label mapping,
prototype aggregation, detector-box patch targets, and Dataset/DataLoader collation.
It also checks true geometric scale perturbation and inverse box mapping, absolute and per-box soft
confidence grounding, optional/partial grounding batches, strict prototype compatibility,
deterministic training-observed mappings, resume-contract validation, and a complete optimizer update
through the training loop.

## Repository layout

```text
src/skeleton_future_anticipation/config.py    dimensions and multi-scale slices
src/skeleton_future_anticipation/parts.py     fine COCO-17 anatomical partition
src/skeleton_future_anticipation/model.py     skeleton student, transition/view predictors, routers
src/skeleton_future_anticipation/losses.py    future 2D/3D targets and complete objective
src/skeleton_future_anticipation/ego_exo4d.py labels, videos, pseudo labels, Dataset, pose adapters
src/skeleton_future_anticipation/temporal.py  shared missing-frame interpolation
src/skeleton_future_anticipation/prepare.py   artifact preparation implementation
src/skeleton_future_anticipation/training.py  training implementation
prepare.py                                   direct artifact-preparation entry point
train.py                                     direct training entry point
experiments/ego_exo4d_probe metadata audit and guarded download command
tests/                      CPU-only causality, order, gradient, and routing tests
```

The Dataset now maps named joints, video timestamps, camera coordinates, fixed teacher timelines,
experiment labels and offline object targets into the tensor contract above. Remaining external
work is downloading the selected complete samples, auditing optional pseudo labels, running the
experiments, and supplying a deployment-time detector/tracker for continuous past 2D pose.
