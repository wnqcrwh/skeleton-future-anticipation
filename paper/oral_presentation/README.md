# ARIN7600 oral presentation source

This directory contains the 40-minute oral-presentation package for the SFA
project.

## Build

Run the following commands from this directory:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error presentation.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error speaker_notes.tex
```

`presentation.pdf` contains 22 timed main slides followed by seven backup and
Q&A slides. The main-slide timing totals exactly 40:00; backup slides are not
included in that total. `speaker_notes.pdf` contains the delivery script,
ten-minute Q&A preparation, pacing checkpoints, and final rehearsal checklist.

## Evaluation scope

- The headline result compares Static E8 with Full E4. Each endpoint contains eight
  cumulative training epochs: eight Static epochs versus four Static and four Full
  epochs.
- Full E4 is higher on all three aggregate metrics and in 10 of 12 horizon-metric
  cells. The two exceptions are mean recall at 1 and 2 seconds; Top-1 and Top-5 still
  improve at both horizons.
- The comparison remains system-level rather than compute-matched or causal because
  the recipes and FLOPs differ. Full E8 is a secondary extended endpoint.
- The alpha audit is a separate same-checkpoint intervention on Full E1.

Before presenting, replace any institutional metadata that has changed and
rehearse once with the actual display computer and clicker.
