# ARIN7600 final report source

Project repository: https://github.com/wnqcrwh/skeleton-future-anticipation

This directory contains the pre-oral LaTeX draft of *Skeleton Future
Anticipation: Whole-Body Forecast-Guided Visual Routing for Multi-Horizon Action
Anticipation*.

## Build

From this directory, run:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The report is split into `sections/` and `drafts/`; `main.tex` is the only entry
point. Figures are stored in `figures/`. The two generation scripts reproduce the
reported charts and system diagrams from frozen values encoded in the scripts.

## Word count

The draft is counted with:

```sh
texcount -inc -sum main.tex
```

The current declared TeXCount `Sum count` is 15,651: 14,630 body-text words, 296
heading words, 572 caption/other words, and 153 inline/displayed-math tokens counted
by TeXCount. It should be refreshed after the final post-oral revision. References
are not included by TeXCount.

## Evidence boundary

- The primary comparison is the fixed Static E8 versus Full A E8 endpoint.
- The alpha audit is a separate intervention on the selected Full A E1 checkpoint.
- All headline classification metrics use the frozen 612-annotation validation split.

## Required manual completion

Before final submission, refresh the word count after revisions; incorporate approved
supervisor/oral feedback; run the institutional Moodle Turnitin workflow; and attach the measured
Turnitin report. This individual-project report follows the interim contribution-table format and
does not add a signature column. The source deliberately does not predict a similarity score.
