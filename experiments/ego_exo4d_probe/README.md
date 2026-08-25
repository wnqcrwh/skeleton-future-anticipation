# Ego-Exo4D feasibility probe

This probe tests the one thing needed before model expansion: whether official keystep timestamps
produce enough causal anticipation windows. It does not download or decode video.

## End-to-end research flow

1. Read the official train/validation keystep segments and preserve the official split and label.
2. For action start `s`, observation length `L`, and horizon `h`, cut exo input to the half-open
   interval `[s-h-L, s-h)`. Discard segments that start too early.
3. Request a 3D teacher window `[s-1.0,s+1.0]`: use the first 0.5 seconds as baseline and
   search for preparatory onset from `s-0.5`; clip at the target segment or pose track and
   right-censor the unavailable remainder. Short bounded joint gaps are interpolated first; the
   first remaining missing raw pose frame then censors that part before time binning, so
   supervision never jumps across a tracking gap.
4. Use synchronized future Aria RGB `[s, s+d]` only as a semantic training-time teacher.
5. Encode local parts and global root motion with anatomical parent/child message passing and the
   multi-scale skeleton Transformer.
6. Predict independent local-part/root onset hazards and a future-view embedding conditioned on
   `h`.
7. Route variable-scale body/object tubes from predicted future parts and attention uncertainty,
   then encode both through one shared, replaceable local video encoder (X3D-S is the lightweight
   default, not a model-level dependency).
8. Score the official whole keystep through fixed action-text prototypes. At inference, remove all
   future teachers and grounding masks.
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
  --max-pose-gap-frames 2
```

When `--pose-dir` is present, the report checks teacher frames inside every action window rather
than merely counting JSON files. At 10 FPS, `teacher_usable_windows` requires four baseline motion
intervals and three searchable motion frames before a gap longer than the configured limit. Isolated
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
with the multi-terabyte default dataset. Subset mode fetches both `downscaled_takes/448` and
`take_trajectory`; the latter supplies the capture-level `trajectory/gopro_calibs.csv` required to
undistort exo frames into the formal `448x784` spatial canvas.
