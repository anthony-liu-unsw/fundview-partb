# Prompt log 05 — Innovation 2: sentiment-quintile event study

## What I wanted
Test whether extreme negative sentiment actually predicts weak forward
returns, and add a historical timeline that annotates market events (this is
Innovation 2).

## Prompt(s)
- "rank ticker-days by extended VADER into five quintiles and compute forward
  1d/3d/5d mean returns and % negative per quintile"
- "add a timeline chart of Q1 forward returns with COVID, rate-hike and SVB
  annotated"

## What the assistant produced
`src/quintile_event_study.py` (build_study, forward_returns, quintile_summary,
long_short_spread) and `results/data/long_short_spread.csv`,
`results/tables/quintile_summary.csv`, plus timeline and spread figures.

## What was wrong or risky
- The forward-return cumulation initially used a rolling product of simple
  returns; pandas `Rolling` has no `.prod`, and multiplying simple returns
  compounds the wrong way for multi-day horizons.
- The aggregate result came out weak (Q1 fwd-3d +0.06%, 48% negative) — it
  would have been easy to over-claim, or to hide, a null result.

## What I changed and why
- Switched to log-return cumulation (`log(1+r).sum()` then exponentiate) and
  verified it by hand against the raw price path.
- Reported the null honestly and added `period_summary()` comparing stress
  windows (COVID early, COVID crash, rate-hike, SVB) against the rest of the
  sample. That is where the effect lives: COVID early −5.34% / 73% negative
  vs +0.28% / 47% for the rest. The report and app now tell that story
  instead of over-claiming the aggregate.
