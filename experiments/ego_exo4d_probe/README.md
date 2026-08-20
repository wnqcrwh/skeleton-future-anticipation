# Ego-Exo4D feasibility probe

This probe tests the one thing needed before model expansion: whether official keystep timestamps
produce enough causal anticipation windows. It does not download or decode video.

## End-to-end research flow

1. Read the official train/validation keystep segments and preserve the official split and label.
2. For action start `s`, observation length `L`, and horizon `h`, cut exo input to the half-open
   interval `[s-h-L, s-h)`. Discard segments that start too early.
3. Request a 3D teacher window `[s-1.0,s+1.0]`: use the first 0.5 seconds as baseline and
   search for preparatory onset from `s-0.5`; clip at the target segment or pose track and
   right-censor the unavailable remainder. Lock each part's available joints at the search
   boundary; the first missing locked joint censors that part, and later joints cannot enter the
   aggregation. Supervision never jumps across a tracking gap.
4. Use synchronized future Aria RGB `[s, s+d]` only as a semantic training-time teacher.
5. Encode local parts and global root motion with anatomical parent/child message passing and the
   multi-scale skeleton Transformer.
6. Predict independent local-part/root motion-change onset hazards and a future-view embedding
   conditioned on `h`; the 3D teacher detects sustained centre-motion and signed internal
   deformation changes, including rotation, expansion, contraction, shear, and reversals.
7. Route a dynamic body tube from predicted future parts and a soft object tube from the predicted
   view, uniformly sample 16 frames, then encode both with one shared X3D-S.
8. Predict the official whole keystep label. At inference, remove both future teachers.
9. Report Top-1/Top-5, class-mean recall, visibility retrieval, and accuracy/FLOPs curves at
   `h={0.5,1,2,4}` seconds.

## Run without dataset files

The included JSON is a schema fixture copied from the documented official format, not research
data. It verifies parsing and causal slicing only:

```bash
PYTHONPATH=src python3 experiments/ego_exo4d_probe/audit.py \
  experiments/ego_exo4d_probe/sample/keystep_segment_train.json
```

## Run after metadata is available

```bash
PYTHONPATH=src python3 experiments/ego_exo4d_probe/audit.py \
  data/ego_exo4d/annotations/keystep_train.json \
  --observation-seconds 4 --horizons 0.5 1 2 4 \
  --pose-dir data/ego_exo4d/annotations/ego_pose/train/body/annotation \
  --pose-fps 10 --pose-source-fps 30 --max-source-frame-delta 1 \
  --onset-min-duration 0.1 --max-pose-gap-frames 2
```

The downloaded v2 layout used by the adapter is:

```text
data/ego_exo4d/
  takes.json
  annotations/keystep_{train,val}.json
  annotations/ego_pose/{train,val}/body/annotation/<take_uid>.json
  annotations/ego_pose/{train,val}/camera_pose/<take_uid>.json
  takes/<take_name>/frame_aligned_videos/downscaled/448/{aria*,cam*}.mp4
```

`takes.json.best_exo` selects the deployment camera. Its synchronized exo video supplies the causal
past RGB. The matching Aria RGB stream is used only as the future semantic teacher. The body JSON
supplies world-space 3D joints for the training-only transition teacher; camera intrinsics and
`annotation2D[best_exo]` can validate the first small probe. For the full experiment, past 2D input
should be produced from exo RGB by the same pose estimator and tracker planned for deployment,
because official EgoPose annotations cover only annotated snippets rather than every training frame.

Raw keystep files contain `step_unique_id`, not a ready contiguous 278-way target. The audit can
measure temporal/pose coverage without a mapping and reports this explicitly as zero mapped labels.
Training must use the official benchmark mapping (or an officially reproducible protocol mapping);
the code intentionally refuses to pretend raw IDs are class indices.

## Baselines

Use exactly the same split, horizons, 4-second observation, 16 sampled RGB frames, X3D-S tube
encoder, optimizer, and 278-way target for every learned baseline:

| Experiment | Past exo RGB | Past 2D skeleton | Future teachers | Learned routing |
|---|---:|---:|---:|---:|
| Frequency prior | no | no | no | no |
| Skeleton-only | no | yes | no | no |
| Global RGB | yes | no | no | no |
| Global RGB + skeleton | yes | yes | no | no |
| Proposed | yes | yes | 3D motion + ego RGB, train only | dynamic body + object |

`GlobalContextBaseline(use_skeleton=False)` implements Global RGB;
`GlobalContextBaseline(use_skeleton=True)` implements naive late fusion. Both use a full-frame crop
and the same tube encoder as the proposed model, so the comparison isolates transition prediction
and routing instead of changing backbone capacity. Skeleton-only uses
`SkeletonTransitionEncoder(...)["skeleton_logits"]`. The proposed model receives no future data at
validation or deployment.

## Observed v2 feasibility

The local metadata audit (4-second history, four horizons) found 60,913 valid train windows and
18,722 validation windows after skipping two and one zero-duration annotations respectively.
Only 1,313 train windows and 247 validation windows have enough contiguous manual 3D pose for at
least one transition target. Multiple horizons share the same future teacher, so these are not
that many independent motion examples.

Consequently, `build_sample_manifest` keeps labelled samples without manual EgoPose by default.
Action and future-view supervision use all eligible samples; the transition loss is masked per
sample and per part. Manual 3D is a sparse high-quality teacher, not a reason to discard the rest
of the keystep data. Before claiming the 3D-teacher branch as the main source of gains, compare it
against broader offline future-pose pseudo-labels (or the separately downloadable official
`ego_pose_pseudo_gt`) and report coverage as well as accuracy.

When `--pose-dir` is present, the report checks teacher frames inside every action window rather
than merely counting JSON files. `teacher_usable_windows` requires at least four baseline motion
frames, 0.15 seconds of baseline, or one more than the required sustained duration, whichever is
larger. It also requires
`max(2, ceil(pose_fps * onset_min_duration))` consecutive searchable motion frames beginning at the
search boundary. This matches the loss's sustained-onset requirement and excludes an unconfirmable
teacher suffix from negative supervision. The configured gap limit applies only to interpolation
of a reliable bilateral root anchor. Local-part
coverage uses the fixed joints visible at the search boundary; losing one censors the part and
newly visible joints are ignored, matching the training loss. Isolated
annotations do not count as velocity observations, while a missing suffix remains valid
right-censoring. Coordinates must be finite, and motion supervision requires a bilateral hip or
shoulder reference. The report includes `teacher_usable_by_part`, root coverage, all-body-part
coverage, and coverage where all ten parts plus root are simultaneously usable.

The downloader is intentionally guarded and exits without network access by default:

```bash
bash experiments/ego_exo4d_probe/download_subset.sh
```

After accepting the dataset license and configuring AWS, inspect the script before opting in.
Download metadata first, audit it, then pass only selected take UIDs to subset mode. Never start
with the multi-terabyte default dataset.
