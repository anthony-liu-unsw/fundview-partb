# Prompt log 04 — Innovation 1: extended VADER finance lexicon

## What I wanted
Make the sector sentiment index finance-aware by extending VADER with a
finance lexicon, with before/after evidence (this is Innovation 1).

## Prompt(s)
- "VADER treats lots of finance language as neutral — make a finance lexicon
  and patch VADER with it"
- "score all headlines with both baseline and extended VADER and give me
  evidence of what changed"

## What the assistant produced
`src/extend_vader.py` with ~70 finance terms (downgrade, outperform, beat,
miss, bullish, bearish, upgrade, rally, slump, volatile, ...) and scalar
valences −4..+4, applied by patching the `SentimentIntensityAnalyzer` in
memory. Evidence in `results/tables/lexicon_evidence.csv` and a chart:
neutral 48.8% -> 44.8%, 4.1% of headlines moved off neutral, 1.3% flipped
sign, correlation of the two sector indices 0.870.

## What was wrong or risky
- I initially proposed valences in the `[intensity, std]` list format that
  some VADER forks use; the installed nltk version expects a plain float.
  Using the wrong format would crash the analyzer.
- Editing the installed nltk package directly would be fragile and untestable
  on the marker's machine.
- A finance lexicon is easy to over-engineer; too many terms makes the
  evidence hard to defend.

## What I changed and why
- Matched the installed nltk API (plain float valences) and verified a sample
  headline by hand before scoring the whole panel.
- Patched the analyzer in memory at runtime instead of editing site-packages,
  so the lexicon is reproducible from `extend_vader.py` alone.
- Kept the lexicon to ~70 defensible terms and reported the modest effect
  sizes honestly (most headlines are still neutral).
