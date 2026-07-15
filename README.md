# HTPN: Horizon-Conditioned Transition-Aware Part Network

HTPN predicts a future semantic action label directly from an observed 3D skeleton sequence:

\[
P(a_{t+h}\mid X_{1:t}, h)
\]

It does **not** generate future poses. The central representation is a grid of temporal slices and
anatomical body parts. The model learns which part changes first during an action transition and
selects different evidence for different prediction horizons.

## Architecture

```text
Past skeleton [B, T, V, C]
        |
Root-relative coordinates + velocity
        |
Joint encoder -> anatomical part pooling
        |
Multi-scale temporal slicing
  short: fine recent motion
  mid:   part activation order
  long:  action context
        |
Inter-slice transition tokens (state, first difference, second difference)
        |
Part-time Transformer
        |
Horizon-conditioned slice/part selection
        |
Future semantic label logits
```

The default NTU-style setup observes 4 seconds at 30 FPS:

| Scale | History | Slice size | Purpose |
|---|---:|---:|---|
| short | 1 s | 0.2 s | local onset cues |
| medium | 2 s | 0.5 s | part activation order |
| long | 4 s | 1 s | action history/context |

## Repository layout

```text
src/htpn/config.py      Model and temporal-scale configuration
src/htpn/parts.py       Skeleton-to-body-part definitions
src/htpn/model.py       HTPN model
src/htpn/data.py        Sliding-window dataset for frame-labelled sequences
src/htpn/losses.py      Classification and transition-boundary losses
scripts/train.py        Minimal training entry point
tests/                  Shape, slicing, and training smoke tests
```

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip install -e . --no-deps
pytest -q
python3 scripts/train.py --synthetic --epochs 2
```

Tested baseline environment:

- Python 3.10 or 3.11;
- PyTorch 2.1–2.x;
- NumPy 1.24–2.x;
- CUDA is optional; CPU execution supports tests and smoke training.

## Expected dataset format

Training data can be stored as one `.npz` file containing object arrays:

```python
sequences[i]  # float32 [T_i, V, C]
labels[i]     # int64   [T_i], semantic label for every frame
```

```bash
python3 scripts/train.py --data path/to/train.npz --num-classes 51
```

The loader creates samples for every valid observation endpoint and prediction horizon. For a
horizon of 1 second at 30 FPS, the target is the semantic label 30 frames after the final observed
frame.

## Research ablations

Recommended ablations isolate the actual contributions:

1. single-scale versus multi-scale slicing;
2. static part tokens versus transition tokens;
3. fixed pooling versus horizon-conditioned selection;
4. no part hierarchy versus anatomical parts;
5. first-order versus first- and second-order slice differences.
