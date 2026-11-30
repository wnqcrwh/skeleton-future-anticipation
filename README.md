# Motion-guided visual routing for future action anticipation

This repository implements causal future action anticipation on Ego-Exo4D. The deployed model
uses only past exocentric RGB, a past RTMW WholeBody133 track, and the requested anticipation
horizon. It never reads future frames, future pose, or a privileged teacher.

## Frozen experiment contract

- Horizons: `0.5, 1, 2, 4` seconds.
- Observation: the half-open interval `[s-h-L, s-h)`; the boundary frame at `s-h` is excluded.
- Skeleton: RTMW WholeBody133 at 15 FPS, stored as `[T, 133, 3]` (`x`, `y`, confidence).
- WholeBody133 order: 17 body + 6 feet + 68 face + 42 hand landmarks (21 per hand).
- Hand landmarks are part of the unified skeleton. They are not an optional hand branch.
- The raw artifact preserves all 133 points. Motion routing and QC use the task-relevant 65 body,
  foot and hand points; the 68 dense face landmarks are masked while the five coarse body head
  landmarks remain active.
- Training unit: one annotation containing all four horizons. A sample is accepted only when RGB
  and WholeBody133 pass the same frozen checks at all four horizons.
- Label vocabulary: built from usable training annotations only; validation cannot create classes.

The active body, foot and hand joints are routed into ten anatomical groups. Each wrist/hand group
contains the body wrist joint and its corresponding 21 hand landmarks. The model predicts future
part paths from past motion, routes visual features along those paths, and classifies with fixed
action-text prototypes. Optional Grounding DINO masks supervise object routing only; they are never
model inputs.

## Final model design

The model has one causal path. A WholeBody133 transition encoder represents ten anatomical groups
and predicts future joint offsets, part activity and transition phase from past pose only. Those
predictions form future part paths. A frozen DINOv2 scene encoder supplies global and patch tokens;
the object router uses the predicted paths to attend to likely future interaction regions. X3D
encodes two RGB tubes: the past body route and the predicted object route. Their features are fused
with skeleton intention and continuous horizon embeddings, then compared with frozen action-text
prototypes. The RGB-only, skeleton-only and static-routing variants are ablations of this same
contract, not separate data pipelines.

There is no future teacher, privileged EgoPose input, COCO-17 production path or optional hand
refinement branch. Grounding masks are optional training-only supervision and are never required at
inference.

## Repository layout

- `src/skeleton_future_anticipation/`: model, losses, data contract, QC, preparation and training.
- `experiments/ego_exo4d_probe/`: Lab22 selection/download and RTMW production scripts.
- `deploy/`: machine-specific environment templates. Secrets belong in an ignored `.env` file.
- `tests/`: CPU contract and regression tests.

Large videos, tracker artifacts, model weights, runs and secrets must not be committed.

## Install

The production GPU environment is Python 3.12, PyTorch 2.8 and CUDA 12.8. On AutoDL, use the
versioned setup script; it installs RTMLib against the pinned GPU ONNX Runtime and headless OpenCV
without also installing their conflicting CPU/GUI packages:

```bash
bash deploy/setup_autodl.sh
```

RTMW execution requires `onnxruntime-gpu` to expose `CUDAExecutionProvider`. The production runner
fails instead of silently falling back to CPU.

## Data and tracker pipeline

Load the checked-in path-only AutoDL configuration, then set the API key only in the shell or an
ignored secret file:

```bash
set -a
source deploy/autodl.env
set +a
export LAB22_API_KEY=...  # never commit this value
export FINAL_ARTIFACTS_DIR="$SFA_ARTIFACTS_DIR/frame_coverage_67"
```

Create the balanced metadata plan first. `RUN_DOWNLOAD=0` is a dry run; `RUN_DOWNLOAD=1` downloads
only the exact exo videos and calibration files selected by the frozen plan.

```bash
RUN_DOWNLOAD=0 bash experiments/ego_exo4d_probe/run_external_tracker_download.sh
RUN_DOWNLOAD=1 bash experiments/ego_exo4d_probe/run_external_tracker_download.sh
```

Run RTMW-l WholeBody133 on the selected causal intervals:

```bash
python experiments/ego_exo4d_probe/run_rtmw_tracker.py \
  --data-root "$EGOEXO_DATA_ROOT" \
  --takes "$EGOEXO_DATA_ROOT/takes.json" \
  --intervals "$SFA_ARTIFACTS_DIR/lab22_external_tracker/external_tracker_intervals.csv" \
  --output-dir "$SFA_ARTIFACTS_DIR/wholebody133" \
  --mode performance \
  --tracker-fps 15
```

Each take produces a pickle-free NPZ plus JSON provenance sidecar. The artifact contains 133
keypoints, confidences, person boxes and temporal identity-link scores. Selection uses temporal
dynamic programming so the tracked person is not chosen independently in every frame. The sidecar
also freezes SHA-256 hashes of the exact detector and pose ONNX files. Re-running this command
without `--overwrite` verifies existing NPZ files and upgrades legacy sidecars with those hashes;
it does not repeat pose inference.

### Data-quality gates

The initial balanced download plan contains 340 unique videos: 247 train takes and 93 validation
takes, with no take shared between the splits. It selects 3,000 train annotations across 100
candidate classes and 935 validation annotations. The 680 initial paths are 340 best-exo 448p MP4
files plus their 340 `gopro_calibs.csv` files. After formal RTMW QC, reserve refill and the stricter
`0.90` reliable-body coverage gate, the frozen experiment in `frame_coverage_67/` contains 67
classes, 2,335 train annotations from 225 takes, and 612 validation annotations from 59 takes.
The frozen train and validation take sets are disjoint.

An annotation reaches training only after all of these checks pass:

1. Lab22 manifest membership and downloader size/checksum verification; exactly one selected video
   and one calibration file per take.
2. A decodable RGB frame at every requested timestamp and a valid camera calibration/spatial
   transform for each of the four causal horizons.
3. A provenance-frozen CUDA RTMW artifact with exactly 133 finite keypoints, probability scores in
   `[0,1]`, matching video hash, model identity, FPS and image size.
4. At least `0.90` reliable-body frame coverage (a bilateral shoulder or hip pair), `0.50`
   task-joint coverage, `0.50` root support, `0.30` median
   confidence, `0.10` coverage for at least one active hand, no missing run longer than six sampled
   frames, and no frame with multiple high-confidence body bones longer than `0.65` of the person
   box diagonal. Dense face landmarks cannot make a body/hand-deficient sample pass. The required
   take-level RTMW `passed` flag also includes a `0.20` median over non-zero
   temporal link scores; annotation preflight does not recompute identity links per window.
5. All four horizons (`0.5, 1, 2, 4` seconds) pass together. A partial annotation is rejected, and
   the final train vocabulary retains only classes with at least 30 usable annotations.

Normalized pose jitter is recorded for ranking and review rather than used as a hard rejection
threshold, because fast real hand motion can also produce large displacement. Blur, exposure and
semantic pose correctness cannot be proven without ground truth; inspect representative
low-confidence, low-link and high-jitter overlays before freezing the formal run. Do not weaken the
automatic thresholds to recover failed samples; use the reserve refill instead.

## Freeze the usable sample universe

Build the final training mapping only after RGB and tracker QC:

```bash
python prepare.py final-mapping \
  --data-root "$EGOEXO_DATA_ROOT" \
  --takes "$EGOEXO_DATA_ROOT/takes.json" \
  --candidate-label-mapping "$FINAL_ARTIFACTS_DIR/target_67_candidate_label_mapping.csv" \
  --train-annotations "$EGOEXO_DATA_ROOT/annotations/keystep_train.json" \
  --tracked-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133" \
  --output "$FINAL_ARTIFACTS_DIR/final_label_mapping.csv" \
  --train-usable-manifest-output "$FINAL_ARTIFACTS_DIR/train_usable.json" \
  --min-count 30

python prepare.py validation-manifest \
  --data-root "$EGOEXO_DATA_ROOT" \
  --takes "$EGOEXO_DATA_ROOT/takes.json" \
  --label-mapping "$FINAL_ARTIFACTS_DIR/final_label_mapping.csv" \
  --val-annotations "$EGOEXO_DATA_ROOT/annotations/keystep_val.json" \
  --tracked-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133" \
  --output "$FINAL_ARTIFACTS_DIR/val_usable.json"
```

The manifests freeze source hashes, calibration hashes, tracker artifact hashes, QC thresholds and
the spatial transform. All QC-qualified annotations are retained by default; class imbalance is
handled by the training sampler. Training refuses incompatible or incomplete manifests.

If formal QC drops any of the 30 planned samples for a class, generate the smallest reserve refill.
The refill interval file preserves the original intervals for every affected take, so rerunning the
tracker with `--overwrite` cannot erase a previously valid portion of that take.

```bash
python experiments/ego_exo4d_probe/plan_tracker_refill.py \
  --data-root "$EGOEXO_DATA_ROOT" \
  --manifest "$EGOEXO_DATA_ROOT/.lab22/manifest.csv.gz" \
  --selected-annotations "$SFA_ARTIFACTS_DIR/lab22_external_tracker/external_tracker_train_annotations.csv" \
  --reserve-annotations "$SFA_ARTIFACTS_DIR/lab22_external_tracker/external_tracker_train_reserve.csv" \
  --existing-intervals "$SFA_ARTIFACTS_DIR/lab22_external_tracker/external_tracker_intervals.csv" \
  --qc-audit "$SFA_ARTIFACTS_DIR/final_train_qc.csv" \
  --validation-annotations "$SFA_ARTIFACTS_DIR/lab22_external_tracker/external_tracker_val_annotations.csv" \
  --candidate-label-mapping "$SFA_ARTIFACTS_DIR/lab22_external_tracker/external_tracker_label_mapping.csv" \
  --output-dir "$SFA_ARTIFACTS_DIR/refill_round1" \
  --target-per-class 35 \
  --max-classes 70 \
  --min-current-usable 20
```

Download `refill_exact_paths.txt`, then run RTMW with `refill_tracker_intervals.csv --overwrite`.
The first refill freezes a recoverable 70-class target. Applying the final `0.90` reliable-body
gate and removing candidates with no validation examples produces the 69-class
`frame_coverage_67/target_67_candidate_label_mapping.csv`; two of those candidates fail the final
30-sample gate, leaving the 67-class frozen experiment above. Do not train against the older
root-level 70-class artifacts, and do not change QC thresholds to make failed samples pass.

After the train and validation manifests are frozen, build the manual review pack from the
authoritative per-take RTMW sidecars:

```bash
python experiments/ego_exo4d_probe/build_manual_qc.py \
  --data-root "$EGOEXO_DATA_ROOT" \
  --takes "$EGOEXO_DATA_ROOT/takes.json" \
  --label-mapping "$FINAL_ARTIFACTS_DIR/final_label_mapping.csv" \
  --train-annotations "$EGOEXO_DATA_ROOT/annotations/keystep_train.json" \
  --val-annotations "$EGOEXO_DATA_ROOT/annotations/keystep_val.json" \
  --train-manifest "$FINAL_ARTIFACTS_DIR/train_usable.json" \
  --val-manifest "$FINAL_ARTIFACTS_DIR/val_usable.json" \
  --tracked-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133" \
  --output-dir "$FINAL_ARTIFACTS_DIR/manual_qc_review"
```

Generate fixed text prototypes after the final mapping exists:

```bash
python prepare.py prototypes \
  --label-mapping "$FINAL_ARTIFACTS_DIR/final_label_mapping.csv" \
  --output "$FINAL_ARTIFACTS_DIR/action_prototypes.pt" \
  --device cuda
```

## Train

```bash
python train.py \
  --data-root "$EGOEXO_DATA_ROOT" \
  --takes "$EGOEXO_DATA_ROOT/takes.json" \
  --label-mapping "$FINAL_ARTIFACTS_DIR/final_label_mapping.csv" \
  --train-annotations "$EGOEXO_DATA_ROOT/annotations/keystep_train.json" \
  --val-annotations "$EGOEXO_DATA_ROOT/annotations/keystep_val.json" \
  --train-usable-manifest "$FINAL_ARTIFACTS_DIR/train_usable.json" \
  --val-usable-manifest "$FINAL_ARTIFACTS_DIR/val_usable.json" \
  --train-tracked-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133" \
  --val-tracked-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133" \
  --prototypes "$FINAL_ARTIFACTS_DIR/action_prototypes.pt" \
  --output-dir "$SFA_RUNS_DIR/main" \
  --dinov2-revision "$DINOV2_REVISION" \
  --experiment-variant full \
  --precision bf16 \
  --epochs 12 \
  --annotations-per-gpu 8 \
  --workers 4 \
  --checkpoint-every-batches 100 \
  --device cuda
```

`latest.pt` is atomically refreshed every 100 optimizer batches and again after every completed
epoch. Every completed epoch is also retained as `checkpoints/epoch_XXX.pt`, so later metric
regression cannot erase an earlier model. Resuming an interrupted mid-epoch checkpoint preserves
its saved model and optimizer state, then intentionally restarts that partially completed epoch
from its first batch. A crash discards at most 99 optimizer updates made after the latest step
checkpoint, but batches already represented by that checkpoint are replayed during the restarted
epoch. `best.pt` remains the best completed validation epoch. Resume with the original command plus
`--resume "$SFA_RUNS_DIR/main/latest.pt"`; use `--checkpoint-every-batches 0` only to disable step
saves.

Evaluate any frozen checkpoint without starting another training epoch. Use the same immutable
arguments as its training run; the command writes `evaluation.json` with per-horizon and aggregate
metrics:

```bash
python evaluate.py \
  --data-root "$EGOEXO_DATA_ROOT" \
  --takes "$EGOEXO_DATA_ROOT/takes.json" \
  --label-mapping "$FINAL_ARTIFACTS_DIR/final_label_mapping.csv" \
  --train-annotations "$EGOEXO_DATA_ROOT/annotations/keystep_train.json" \
  --val-annotations "$EGOEXO_DATA_ROOT/annotations/keystep_val.json" \
  --train-usable-manifest "$FINAL_ARTIFACTS_DIR/train_usable.json" \
  --val-usable-manifest "$FINAL_ARTIFACTS_DIR/val_usable.json" \
  --train-tracked-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133" \
  --val-tracked-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133" \
  --prototypes "$FINAL_ARTIFACTS_DIR/action_prototypes.pt" \
  --output-dir "$SFA_RUNS_DIR/main" \
  --resume "$SFA_RUNS_DIR/main/best.pt" \
  --dinov2-revision "$DINOV2_REVISION" \
  --experiment-variant full \
  --precision bf16 \
  --workers 4 \
  --device cuda
```

For multiple GPUs, launch the same command with `torchrun`; annotations are kept intact across
ranks. Checkpoints include the frozen manifests, mapping, prototype, DINOv2 revision, verified
X3D-S weight hash, precision and experiment variant. X3D-S is genuinely frozen for the first three
epochs and then unfrozen; BF16 autocast is used on supported CUDA GPUs.

The required architecture ablations reuse exactly the same manifests and command. Change only
`--experiment-variant` and `--output-dir`:

```bash
common_args=(
  --data-root "$EGOEXO_DATA_ROOT"
  --takes "$EGOEXO_DATA_ROOT/takes.json"
  --label-mapping "$FINAL_ARTIFACTS_DIR/final_label_mapping.csv"
  --train-annotations "$EGOEXO_DATA_ROOT/annotations/keystep_train.json"
  --val-annotations "$EGOEXO_DATA_ROOT/annotations/keystep_val.json"
  --train-usable-manifest "$FINAL_ARTIFACTS_DIR/train_usable.json"
  --val-usable-manifest "$FINAL_ARTIFACTS_DIR/val_usable.json"
  --train-tracked-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133"
  --val-tracked-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133"
  --prototypes "$FINAL_ARTIFACTS_DIR/action_prototypes.pt"
  --dinov2-revision "$DINOV2_REVISION"
  --precision bf16
  --workers 4
  --device cuda
)
for variant in rgb-only skeleton-only static-routing body-only; do
  python train.py \
    "${common_args[@]}" \
    --experiment-variant "$variant" \
    --output-dir "$SFA_RUNS_DIR/$variant"
done
```

`body-only` masks joints 17--132 while preserving the WholeBody133 tensor contract;
`static-routing` replaces predicted motion paths with the latest observed locations and uniform
valid-part body routing. `rgb-only` and `skeleton-only` bypass the other modality and disable losses
that require routed outputs. Grounding supervision is valid only for `full`, `body-only`, and
`static-routing`.

## Required evaluation

Report Top-1, Top-5 and class-mean recall for each horizon and their mean. The final ablation table
must include RGB-only, skeleton-only, static routing, motion-guided routing, routed
body+feet+hands versus body-only masking, optional grounding supervision, and efficiency
(parameters, FLOPs, throughput).
Qualitative results should show successful routing, identity/QC failures and representative error
cases. External tracker robustness is measured by confidence/coverage perturbations of the frozen
tracks; it does not change the formal input contract.

## Verification

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Before a full run, execute one RTMW take and one bounded training batch on the target GPU. A run is
formal only when all four horizons, RGB, WholeBody133 QC, artifact provenance and manifest hashes
pass together.
