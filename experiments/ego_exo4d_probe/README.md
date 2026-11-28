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

## Select the external-tracker subset from Lab22 v2

When an external 2D tracker supplies the causal pose, official EgoPose coverage must not limit the
training take list. The metadata-only command below requires a Lab22 v2 manifest, a resolvable
best-exo 448p stream, and `gopro_calibs.csv`; it keeps only complete four-horizon annotations and
derives the class vocabulary from train annotations alone. The default 72-hour profile keeps the
100 most-supported eligible train labels, caps tracker candidates at 30 annotations per label and
validation at 10, then greedily picks takes that cover the most remaining label deficits. It never
downloads data.

```bash
PYTHONPATH=src python3 experiments/ego_exo4d_probe/select_external_tracker_takes.py \
  --data-root data/ego_exo4d \
  --label-mapping artifacts/lab22_quality/candidate_label_mapping.csv \
  --output-dir artifacts/lab22_external_tracker \
  --min-train-annotations 30 \
  --max-classes 100 \
  --train-annotations-per-class 30 \
  --val-annotations-per-class 10 \
  --tracker-warmup-seconds 1
```

The JSON report includes selected train/validation takes, class coverage, total video duration,
the size of Lab22's part-level `exo + take_trajectory` download, and the theoretical size of only
the best-exo video plus calibration files. The selector also writes a contiguous 100-class mapping
and the exact balanced annotation lists. Validation labels are reported but never used to alter the
train-owned vocabulary. It also writes merged past-only tracker intervals and undispatched reserve
annotations. Metadata can establish label balance and file availability; it cannot see blur,
occlusion, or tracker confidence, which must be audited after the tracker pilot.

### Run selection and exact download on the GPU machine

Install the pinned Lab22 client in the same Python environment as the project, copy `.env.example`
to the ignored `.env`, and set `LAB22_API_KEY` plus the desired `EGOEXO_DATA_ROOT`. The runner first
downloads about 55 MB of Keystep metadata when needed, regenerates the train-owned mapping and take
selection, then hands only the exact best-exo and calibration paths to Lab22's resumable,
checksum-verified downloader.

```bash
python -m pip install lab22==0.1.4
cp .env.example .env
# Edit .env; do not commit or print the API key.

# Safe plan only. Nothing is downloaded.
bash experiments/ego_exo4d_probe/run_external_tracker_download.sh

# Perform metadata + exact-file download.
RUN_DOWNLOAD=1 bash experiments/ego_exo4d_probe/run_external_tracker_download.sh
```

With the current v2 metadata, the default profile selects 100 classes, 3,000 train candidates and
935 validation annotations across 340 unique takes. It requires approximately 6.04 GB for the exact
best-exo videos plus `gopro_calibs.csv` files, while the merged causal tracker intervals take about
7.62 hours including one second of past-only warm-up. Keep at least 12 GB free for downloads and
temporary files. Do not replace the exact downloader with
`--parts downscaled_takes/448 take_trajectory`: that part-level command
downloads every exo camera and full trajectories. For the later 133-point tracker outputs, feature
caches and checkpoints, reserve 30--40 GB for the whole experiment workspace.

The old AWS-era downloader below is retained only for legacy environments and should not be used
for new Lab22 downloads:

```bash
bash experiments/ego_exo4d_probe/download_subset.sh
```

After accepting the dataset license and configuring AWS, inspect the script before opting in.
Download metadata first, audit it, then pass only selected take UIDs to subset mode. Never start
with the multi-terabyte default dataset. Subset mode fetches both `downscaled_takes/448` and
`take_trajectory`; the latter supplies the capture-level `trajectory/gopro_calibs.csv` required to
undistort exo frames into the formal `448x784` spatial canvas.
