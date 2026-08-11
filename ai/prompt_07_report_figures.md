# Prompt log 07 — Report figures

## What I wanted
Generate the full set of report exhibits (the brief's required figures and
tables) in one reproducible script.

## Prompt(s)
- "produce all the report figures for Part B and save them into
  results/figures"
- "every figure must be self-contained: caption, labelled axes, units, sample
  period"

## What the assistant produced
`scripts/make_figures.py` generating 12 figures (fund growth, risk-adjusted
performance, weights heatmap, drawdown, weights over time, sector index
baseline vs extended, sector sentiment heatmap, lexicon evidence, quintile
forward returns, quintile timeline, long/short cumulative spread, fusion
before/after) plus `results/tables/lexicon_evidence.csv`.

## What was wrong or risky
- Figure keys were inconsistently named between the script and the config
  (camelCase vs snake_case), so some figures silently produced empty frames.
- `tight_layout()` conflicted with the repo figure theme's
  `constrained_layout` setting and raised a RuntimeError on colorbar-bearing
  charts.

## What I changed and why
- Made the method keys snake_case everywhere and validated every PNG is
  non-blank.
- Removed all `tight_layout()` calls and let `constrained_layout` handle the
  layout; re-ran to confirm all 12 figures render.
