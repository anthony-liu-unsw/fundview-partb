# Prompt log 08 — Streamlit app

## What I wanted
Build the FundView app: four pages reading only the precomputed CSVs, with a
coherent design, and no backtests or VADER running at runtime.

## Prompt(s)
- "build the Streamlit app with Dashboard, Fund Detail, Sentiment Analytics
  and Allocation Tool pages"
- "the app must read only the precomputed CSVs — no backtests or VADER at
  runtime"
- (after reviewing the week 10 revision deck) "add a fee input to the
  allocation tool so it shows net-of-fee growth"

## What the assistant produced
`streamlit_app.py` with 4 pages, cached CSV loading, the fins colour scheme,
and the quintile study callout. All pages pass a Streamlit AppTest smoke test.

## What was wrong or risky
- Early versions had import-order, an unused variable, an f-string bug, a
  newline-merge defect in a DataFrame column, and a matplotlib tick-label
  warning that would look sloppy on deployment.
- The allocation tool originally had no fee concept, so a user could not see
  the net-of-fee result the course material expects.

## What I changed and why
- Fixed the lint issues and the tick-label warning so the deployed app logs
  cleanly.
- Added a management-fee slider (bps p.a.) that is applied to the combined
  daily return before computing growth, drawdown and Sharpe, matching the
  week 10 allocation-tool flow. Re-ran the AppTest for all four pages.
