# Ego-Exo4D external-tracker pipeline

This directory contains the only active data path for the final experiment:

1. `run_external_tracker_download.sh` obtains Lab22 metadata, builds a balanced annotation plan and
   downloads the exact required exo videos plus calibrations.
2. `select_external_tracker_takes.py` freezes train/validation annotations, causal tracker intervals
   and a reserve pool for incremental replacement after QC.
3. `download_external_tracker_subset.py` performs resumable exact-path downloads.
4. `run_rtmw_tracker.py` runs RTMW-l WholeBody133 at 15 FPS, links the primary person through time,
   validates quality and writes NPZ artifacts with JSON provenance.
5. `plan_tracker_refill.py` uses the formal annotation-level QC audit to restore per-class counts
   from the reserve pool while preferring already-downloaded takes.

WholeBody133 is always 17 body + 6 feet + 68 face + 42 hands. The hand points are required unified
skeleton inputs, not an optional branch. No official EgoPose or future teacher is used.

The formal quality gate verifies file checksums, RGB decoding, calibration, tracker provenance,
coverage, confidence, root/hand support, missing gaps and all four horizons. Temporal identity is a
take-level RTMW gate over non-zero link scores and is not recomputed per annotation window.
Train and validation take sets must be disjoint. Use the root [README](../../README.md) for the
numeric thresholds, model design and complete commands. Keep API keys in an ignored environment
file; never put them in scripts, manifests or Git.
