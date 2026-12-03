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

## Evidence boundary

- The headline result compares the frozen Static E8 and Full A E8 endpoints.
- This is a system-level comparison and is not compute matched: Full A starts
  from Static E4 and then receives eight Full epochs.
- The alpha audit is a separate same-checkpoint intervention on A E1.

Before presenting, replace any institutional metadata that has changed and
rehearse once with the actual display computer and clicker.
