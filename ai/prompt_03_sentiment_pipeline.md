# Prompt log 03 — Sentiment pipeline and sector index

## What I wanted
Score every project headline with VADER and build the lagged sector sentiment
index that the fund fusion and app will use.

## Prompt(s)
- "build the sentiment pipeline: VADER compound per headline, then a sector
  sentiment index, lagged by one day"
- "the index should be equal-weight across tickers within each sector"
- "no-headline days should count as neutral, not be dropped"

## What the assistant produced
`src/sentiment.py` (score_headlines -> ticker-day sentiment -> sector index),
`results/data/sector_sentiment_index.csv` and the baseline variant. 146,830
headlines scored after dedup.

## What was wrong or risky
- News dates are UTC timezone-aware, price dates are timezone-naive; merging
  directly would misalign days.
- Deduplicating on ticker + date alone would delete real same-day articles.
- Headline date -> trading day mapping needs "next trading day" semantics, not
  same-day.
- Raw headline text must stay intact (VADER needs the original tokenization,
  stopwords included).

## What I changed and why
- Normalised news dates to naive UTC before merging (kept the raw UTC offset
  for the record).
- Dedup on ticker + date + title only.
- Used `merge_asof(direction="forward")` so a headline is tradeable on the
  next trading day.
- Lagged the index by one trading day (Monday headlines drive Tuesday's
  trade), no-headline days set to 0 (neutral).
