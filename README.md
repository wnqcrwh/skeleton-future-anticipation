# Motion-guided visual routing for future action anticipation

This repository implements causal future action anticipation on Ego-Exo4D. The deployed model
uses only past exocentric RGB, a past RTMW WholeBody133 track, and the requested anticipation
horizon. During training only, a frozen RTMW teacher supplies future 2D pose pseudo-labels; neither
future RGB nor teacher pose is an inference-time input.

## Project outputs

- Final-report source and build instructions: [`paper/final_report/`](paper/final_report/)
- Compiled final report: [`paper/final_report/main.pdf`](paper/final_report/main.pdf)
- Forty-minute oral-presentation source and slides: [`paper/oral_presentation/`](paper/oral_presentation/)
- Public source repository: <https://github.com/wnqcrwh/skeleton-future-anticipation>

The repository intentionally excludes licensed videos, derived pose artifacts, checkpoints,
training logs, frozen data-derived metadata, credentials and machine-specific secrets.
Reproduction therefore requires an authorised Ego-Exo4D copy, the explicitly identified frozen
metadata inputs, and regeneration of the remaining derived artifacts described below.

GitHub exposes the repository's machine-readable citation through [`CITATION.cff`](CITATION.cff).
No open-source licence is granted by this repository at present; contact the author before reusing
or redistributing the implementation beyond permitted academic review.

## Frozen reported result

The report's primary comparison uses one frozen validation split and seed 7. Higher is better for
all three metrics.

| Reporting endpoint | Top-1 (%) | Top-5 (%) | Mean recall (%) |
| --- | ---: | ---: | ---: |
| Static E8 | 8.6193 | 29.1667 | 9.2386 |
| Full E4 | 9.9673 | 30.5147 | 10.0036 |
| Full E4 - Static E8 (percentage points) | +1.3480 | +1.3480 | +0.7650 |

Static E8 contains eight Static stages; Full E4 contains four Static stages followed by four Full
stages. The primary comparison therefore aligns eight cumulative stage passes. Full E4 is
numerically higher in 10 of 12 horizon-by-metric cells and improves Top-1 and Top-5 at every
horizon. Mean recall is lower by 0.1546 points at 1 second and 0.2997 points at 2 seconds, which
shows that the ranking gains are uneven across classes. A class-level cause cannot be assigned
without a per-class audit and more seeds.

This remains a **single-seed, frozen-validation, system-level comparison**, not a compute-matched
component ablation: the two recipes differ in sampling, optimisation, X3D scheduling and auxiliary
supervision, and their FLOPs were not equated. Full E8 is retained only as the original extended
endpoint; it adds 0.2860 Top-1, 0.3268 Top-5 and 0.3089 mean-recall points over Full E4. A separate
same-checkpoint audit uses Full E1 and changes only the joint inference-time routing coefficient;
it must not be conflated with the aligned-stage comparison. See the report for the complete
horizon table, artifact hashes and limitations.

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
- Training-only trajectory teacher: 15 fixed samples on `[s-0.5,s+1.0]`; samples after the action
  end or without an exact tracker frame are masked rather than used to reject the annotation.
- Label vocabulary: built from usable training annotations only; validation cannot create classes.

The active body, foot and hand joints are routed into ten anatomical groups. Each wrist/hand group
contains the body wrist joint and its corresponding 21 hand landmarks. The model predicts future
part paths from past motion, routes visual features along those paths, and classifies with fixed
action-text prototypes. Optional Grounding DINO masks supervise object routing only; they are never
model inputs.

## Final model design

The model has one causal path. A WholeBody133 transition encoder represents ten anatomical groups
and predicts future joint offsets, part activity and transition phase from past pose only. A
part-balanced SmoothL1 target supervises the raw future offsets during training. Those
predictions form future part paths. A frozen DINOv2 scene encoder supplies global and patch tokens;
the object router uses the predicted paths to attend to likely future interaction regions. X3D
encodes two RGB tubes: the past body route and the predicted object route. Their features are fused
with skeleton intention and continuous horizon embeddings, then compared with frozen action-text
prototypes. The RGB-only, skeleton-only and static-routing variants are ablations of this same
contract, not separate data pipelines.

There is no future RGB input, EgoPose dependency, COCO-17 production path or optional hand
refinement branch. The future WholeBody133 track is a frozen training-only pseudo-label, not ground
truth. Grounding masks are optional training-only supervision and are never required at inference.

## Repository layout

- `src/skeleton_future_anticipation/`: model, losses, data contract, QC, preparation and training.
- `experiments/ego_exo4d_probe/`: Lab22 selection/download and RTMW production scripts.
- `deploy/`: machine-specific environment templates. Secrets belong in an ignored `.env` file.
- `tests/`: CPU contract and regression tests.
- `paper/final_report/`: LaTeX report, generated figures and compiled pre-oral PDF.
- `paper/oral_presentation/`: Beamer deck, compiled slides and speaker notes for the 40-minute oral.

Large videos, tracker artifacts, model weights, runs and secrets must not be committed.

## Install

The production GPU environment is Python 3.12, PyTorch 2.8 and CUDA 12.8. On AutoDL, use the
versioned setup script; it installs RTMLib against the pinned GPU ONNX Runtime and headless OpenCV
without also installing their conflicting CPU/GUI packages:

```bash
bash deploy/setup_autodl.sh
```

For source inspection and CPU contract tests in an already compatible Python 3.12 environment,
install the package and development tools with `python -m pip install -e ".[dev]"`. The AutoDL
script remains the authoritative way to reproduce the pinned CUDA/RTMW environment.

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

The exact candidate vocabulary is a frozen external metadata input derived from the authorised
annotations after reserve refill and QC. It is not distributed in this source-only release and the
repository does not claim a one-command reconstruction of that curation step. Before running the
commands below, place the 69-candidate CSV at
`$FINAL_ARTIFACTS_DIR/target_67_candidate_label_mapping.csv` and verify SHA-256
`4445a73a066f63762ab00174d54f20a709bfb3fb97d91bb75a7f3a5cf5e0318c`. The subsequent
`final-mapping` command deterministically removes candidates that fail the 30-sample gate and
produces the reported 67-class mapping with SHA-256
`06aea04fbf000f98c7eee2a41f19264367262f7d7d083c6b77c77e42f6799e77`.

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

Only after the usable manifests are frozen, plan the exact teacher frames missing from the causal
track and generate the independent training-only artifact without overwriting that track:

```bash
python experiments/ego_exo4d_probe/plan_future_pose_intervals.py \
  --train-usable-manifest "$FINAL_ARTIFACTS_DIR/train_usable.json" \
  --val-usable-manifest "$FINAL_ARTIFACTS_DIR/val_usable.json" \
  --train-core-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133" \
  --val-core-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133" \
  --output "$SFA_ARTIFACTS_DIR/future_pose_teacher/future_pose_tracker_intervals.csv"

python experiments/ego_exo4d_probe/run_rtmw_tracker.py \
  --data-root "$EGOEXO_DATA_ROOT" \
  --takes "$EGOEXO_DATA_ROOT/takes.json" \
  --intervals "$SFA_ARTIFACTS_DIR/future_pose_teacher/future_pose_tracker_intervals.csv" \
  --anchor-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133" \
  --output-dir "$SFA_ARTIFACTS_DIR/wholebody133_future" \
  --mode performance \
  --tracker-fps 15

python experiments/ego_exo4d_probe/calibrate_trajectory_scale.py \
  --data-root "$EGOEXO_DATA_ROOT" \
  --takes "$EGOEXO_DATA_ROOT/takes.json" \
  --label-mapping "$FINAL_ARTIFACTS_DIR/final_label_mapping.csv" \
  --train-annotations "$EGOEXO_DATA_ROOT/annotations/keystep_train.json" \
  --train-usable-manifest "$FINAL_ARTIFACTS_DIR/train_usable.json" \
  --train-tracked-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133" \
  --train-future-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133_future" \
  --beta 0.05 \
  --output "$FINAL_ARTIFACTS_DIR/trajectory_scale.json"
```

The future plan includes eight recent frames from the frozen causal track before every independent
refill segment. The future run hard-anchors RTMW selection to that identity, then requires at least
five matching overlap frames per segment, median box IoU at least `0.70`, and median body-joint
distance at most `0.10` of the anchor box diagonal. It fails closed instead of silently joining a
different person. Anchor frames are used only for identity QC; the dataset continues to prefer the
frozen causal artifact wherever it already has a frame. The formal calibration produced the
trajectory scale `0.06026466475265795`; if any input artifact changes, recompute it rather than
copying the reported constant.

## Train

Rebuild the archived Static source run first. This command is reconstructed from the arguments
embedded in its immutable checkpoint, not inferred from defaults. `epoch_004.pt` is the transfer
source for Full, `epoch_008.pt` is the primary Static reporting endpoint, and the Static job was
configured for 12 epochs in total:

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
  --output-dir "$SFA_RUNS_DIR/static_routing_coverage90_67_batch8" \
  --dinov2-revision "$DINOV2_REVISION" \
  --experiment-variant static-routing \
  --precision bf16 \
  --epochs 12 \
  --annotations-per-gpu 8 \
  --workers 2 \
  --lr 3e-4 \
  --x3d-lr 3e-5 \
  --freeze-x3d-epochs 1 \
  --weight-decay 1e-4 \
  --grad-clip 1.0 \
  --grounding-weight 0 \
  --train-sampling sqrt-balanced \
  --seed 7 \
  --checkpoint-every-batches 50 \
  --device cuda
```

The command below is the formal Full recipe template. Set `STATIC_E4_CHECKPOINT` to the verified
`epoch_004.pt` from that Static run; the final report records the immutable experiment contract and
hashes. Paths remain environment-specific and are deliberately not hard-coded in this repository.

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
  --train-future-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133_future" \
  --val-future-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133_future" \
  --prototypes "$FINAL_ARTIFACTS_DIR/action_prototypes.pt" \
  --output-dir "$SFA_RUNS_DIR/full_motion_semantic_gated_from_static_e4_all2335" \
  --resume "$STATIC_E4_CHECKPOINT" \
  --transfer-static-to-full \
  --dinov2-revision "$DINOV2_REVISION" \
  --experiment-variant full \
  --precision bf16 \
  --epochs 8 \
  --annotations-per-gpu 8 \
  --workers 2 \
  --lr 3e-4 \
  --static-transfer-lr 3e-5 \
  --x3d-lr 3e-6 \
  --freeze-x3d-epochs 0 \
  --static-routing-warmup-epochs 0 \
  --dynamic-routing-ramp-epochs 0 \
  --future-branch-weight 0.1 \
  --trajectory-weight 0.2 \
  --trajectory-beta 0.05 \
  --trajectory-scale 0.06026466475265795 \
  --transition-weight 0.1 \
  --transition-motion-threshold 0.15 \
  --grounding-weight 0 \
  --train-sampling natural \
  --seed 7 \
  --checkpoint-every-batches 100 \
  --device cuda
```

`--transfer-static-to-full` is a weights-only initialization, not a resume. It loads only the
shared modules that actually trained in the static checkpoint; the transition/path modules,
optimizer, scheduler, epoch counter, best score and RNG state are reset. The formal Full run uses
no routing warm-up or alpha ramp: low gate priors and a zero-initialised semantic residual provide
the conservative Static anchor instead. The trajectory scale is the frozen constant-last-pose
SmoothL1 baseline; recompute and record it if the teacher artifact changes.

`latest.pt` is atomically refreshed every 100 optimizer batches and again after every completed
epoch. Every completed epoch is also retained as `checkpoints/epoch_XXX.pt`, so later metric
regression cannot erase an earlier model. Resuming an interrupted mid-epoch checkpoint preserves
its saved model and optimizer state, then intentionally restarts that partially completed epoch
from its first batch. A crash discards at most 99 optimizer updates made after the latest step
checkpoint, but batches already represented by that checkpoint are replayed during the restarted
epoch. `best.pt` remains the best completed validation epoch. To resume the new run, remove
`--transfer-static-to-full` and point `--resume` to
`$SFA_RUNS_DIR/full_motion_semantic_gated_from_static_e4_all2335/latest.pt`; use
`--checkpoint-every-batches 0` only to disable step saves.

Evaluate any frozen checkpoint without starting another training epoch. Set `FULL_CHECKPOINT` to
the intended immutable checkpoint (E4 for the primary aligned-stage endpoint, E8 for the extended
endpoint, or E1 for the separately reported same-checkpoint audit), and use the same arguments as
its training run. The command writes
`evaluation.json` with per-horizon and aggregate metrics:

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
  --train-future-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133_future" \
  --val-future-pose-dir "$SFA_ARTIFACTS_DIR/wholebody133_future" \
  --prototypes "$FINAL_ARTIFACTS_DIR/action_prototypes.pt" \
  --output-dir "$SFA_RUNS_DIR/full_frozen_eval" \
  --resume "$FULL_CHECKPOINT" \
  --dinov2-revision "$DINOV2_REVISION" \
  --experiment-variant full \
  --evaluation-routing-alpha 1.0 \
  --lr 3e-4 \
  --static-transfer-lr 3e-5 \
  --x3d-lr 3e-6 \
  --future-branch-weight 0.1 \
  --trajectory-weight 0.2 \
  --trajectory-beta 0.05 \
  --trajectory-scale 0.06026466475265795 \
  --transition-weight 0.1 \
  --transition-motion-threshold 0.15 \
  --grounding-weight 0 \
  --epochs 8 \
  --annotations-per-gpu 8 \
  --freeze-x3d-epochs 0 \
  --static-routing-warmup-epochs 0 \
  --dynamic-routing-ramp-epochs 0 \
  --train-sampling natural \
  --seed 7 \
  --precision bf16 \
  --workers 2 \
  --device cuda
```

For the separately reported Full E1 audit, repeat the same evaluation with
`--evaluation-routing-alpha 0` and a different output directory. This is a paired joint-pathway
intervention: the coefficient controls both forecast-guided geometry and the motion-semantic
residual. It is not a retrained, one-variable architecture ablation. Historical static-routing runs
also used the earlier objective without trajectory supervision.

For multiple GPUs, launch the same command with `torchrun`; annotations are kept intact across
ranks. Checkpoints include the frozen manifests, future-teacher tree hashes, mapping, prototype,
DINOv2 revision, verified X3D-S weight hash, precision and experiment variant. In the documented
static-transfer run X3D is trainable from the first new epoch; BF16 autocast is used on supported
CUDA GPUs.

The code also supports `rgb-only`, `skeleton-only`, `static-routing`, and `body-only` experiment
variants. `body-only` masks joints 17--132 while preserving the WholeBody133 tensor contract;
`static-routing` replaces predicted motion paths with the latest observed locations and uniform
valid-part body routing. `rgb-only` and `skeleton-only` bypass the other modality and disable losses
that require routed outputs. These variants are useful for future matched-recipe retraining, but
the current report does not present them as completed evidence. Any formal comparison must carry
the entire immutable data, optimisation and checkpoint contract rather than changing only the
variant name in an otherwise default command.

## Evaluation protocol and follow-up work

Report Top-1, Top-5 and class-mean recall for each horizon and their aggregate. The submitted report
uses the cumulative-stage-aligned Static E8 versus Full E4 comparison, treats Full E8 as an
extended-training result, and reports the separate Full E1 same-checkpoint alpha audit described
above. RGB-only, skeleton-only, body-only masking, grounding, efficiency, tracker-perturbation and
multi-seed experiments remain useful follow-up evaluations; they are not presented as completed
evidence in the current report.

## Verification

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Before a full run, execute one RTMW take and one bounded training batch on the target GPU. A run is
formal only when all four horizons, RGB, WholeBody133 QC, artifact provenance and manifest hashes
pass together.
