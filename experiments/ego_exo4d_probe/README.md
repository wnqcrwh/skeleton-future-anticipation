# Ego-Exo4D external-tracker pipeline

This directory contains the active data and audit path for the final experiment:

1. `run_external_tracker_download.sh` obtains Lab22 metadata, builds a balanced annotation plan and
   downloads the exact required exo videos plus calibrations.
2. `select_external_tracker_takes.py` freezes train/validation annotations, causal tracker intervals
   and a reserve pool for incremental replacement after QC.
3. `download_external_tracker_subset.py` performs resumable exact-path downloads.
4. `run_rtmw_tracker.py` runs RTMW-l WholeBody133 at 15 FPS, links the primary person through time,
   validates quality and writes NPZ artifacts with JSON provenance.
5. `plan_tracker_refill.py` uses the formal annotation-level QC audit to restore per-class counts
   from the reserve pool while preferring already-downloaded takes.
6. `plan_future_pose_intervals.py` identifies only the additional frames required by the
   training-only future-pose pseudo-teacher.
7. A second `run_rtmw_tracker.py` pass writes the future teacher to a separate directory while
   anchoring identities to the frozen causal track; it never overwrites the inference input.
8. `calibrate_trajectory_scale.py` computes the constant-last-pose Smooth-L1 reference scale from
   the frozen training universe.
9. `smoke_gradient_contract.py` checks that trajectory/hazard supervision reaches the forecast
   branch while action cross-entropy cannot redefine the detached forecast outputs through the
   routing consumers.

`select_take_disjoint_heldout.py` is an optional planning/audit utility for creating a third split
whose takes exclude an existing train/validation universe. It did not create the formal 67-class
train/validation manifests reported in the paper.

WholeBody133 is always 17 body + 6 feet + 68 face + 42 hands. The hand points are required unified
skeleton inputs, not an optional branch. No official EgoPose stream is used. Past RTMW tracks are
the only pose input at inference; a separately generated RTMW future track is a noisy,
training-only pseudo-label rather than ground truth or a model input.

The formal quality gate verifies file checksums, RGB decoding, calibration, tracker provenance,
coverage, confidence, root/hand support, missing gaps and all four horizons. Temporal identity is a
take-level RTMW gate over non-zero link scores and is not recomputed per annotation window.
Train and validation take sets must be disjoint. The future-teacher tree, usable manifests, label
mapping and calibration output are hashed into the run contract. Use the root
[README](../../README.md) for numeric thresholds, the final model design and complete commands.
Keep API keys in an ignored environment file; never put them in scripts, manifests or Git.
