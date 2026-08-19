# IKEA ASM data probe

This small probe checks whether IKEA ASM annotations can be converted into causal future-label
windows for the new skeleton model. It deliberately does not download the full video dataset.

The official IKEA ASM action annotations contain `gt_segments.json` in ActivityNet-style format:

```text
database[video].subset
database[video].annotation[*].label
database[video].annotation[*].segment = [start_frame, end_frame]
```

Run the included synthetic schema fixture first:

```bash
python3 experiments/ikea_asm_probe/audit.py \
  experiments/ikea_asm_probe/sample/gt_segments.json \
  --pose-dir experiments/ikea_asm_probe/sample/pose
```

Then download the official **Action annotations** archive from the
[IKEA ASM repository](https://github.com/IkeaASM/IKEA_ASM_Dataset), extract it outside Git, and run:

```bash
python3 experiments/ikea_asm_probe/audit.py /path/to/gt_segments.json
```

The report includes invalid segments, class frequencies, transition counts, and temporal-window
coverage for an observation length and one or more future horizons. Segment coordinates are frame
indices, not seconds.

This is a data feasibility check, not a benchmark result. Before training, the IKEA ASM joint set
must be converted to a stable tracked-person sequence and mapped to the model's six body parts.
