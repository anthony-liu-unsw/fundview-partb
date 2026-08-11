# Prompt log 06 — Sentiment fusion tilt

## What I wanted
Fuse the sentiment signal into a fund: overweight the top-3 sentiment sectors
and underweight the bottom-3, then compare before/after.

## Prompt(s)
- "tilt the Equity Max-Sharpe fund by overweighting the top-3 sentiment
  sectors by 5% and underweighting the bottom-3"
- "compare before and after with the standard performance metrics"

## What the assistant produced
`src/fusion.py` (tilt reweighted out of the Equity Max-Sharpe weights, then the
walk-forward OOS is re-run) and `results/tables/fusion_comparison.csv`.

## What was wrong or risky
- The sector mapping had to come from the deduplicated ticker->sector map,
  otherwise duplicated headlines/ticks would double-count.
- The result is a modest negative: Sharpe 0.566 -> 0.546, growth 1.348 ->
  1.334. There is pressure to tweak the tilt until it "wins".

## What I changed and why
- Sourced the sector map from the deduped list before computing any tilt.
- Kept the negative result as the honest finding and made sure the report
  explains it (this matches the course material: a hand-set tilt often
  underperforms, and tuning on the past risks overfitting). The app shows the
  comparison table either way.
