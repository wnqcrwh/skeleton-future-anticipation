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
  data/ego_exo4d/annotations/keystep_benchmark/keystep_segment_train.json \
  --observation-seconds 4 --horizons 0.5 1 2 4 \
  --pose-dir data/ego_exo4d/annotations/ego_pose/train/body/annotation \
  --pose-fps 30 --onset-min-duration 0.1 --max-pose-gap-frames 6
```

When `--pose-dir` is present, the report checks teacher frames inside every action window rather
than merely counting JSON files. `teacher_usable_windows` requires at least five baseline motion
frames, or one more than the required sustained duration when that is larger. It also requires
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
