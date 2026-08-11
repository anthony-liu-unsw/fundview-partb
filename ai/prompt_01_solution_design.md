# Prompt log 01 — Part B solution design

## What I wanted
Plan the full Part B solution covering funds, sentiment, innovations, and app, at HD standard.

## Prompt(s)
- "what did we do so far"
- "Required minimum: a combined equity-plus-crypto fund with at least two optimisation methods. Higher band: equity-only and crypto-only funds, extra or novel methods, a sentiment fusion that adds value, and standout app features. i believe you are right, I do have to include equity + crypto fund in my report B in end"
- "so will you suggest ... in part b solution will be enough and innovative to get good report"
- "can you give me a detail description like the innovation 1 and 2 i just send style to what part b solution/innovation should look like"
- "just curious, for Required minimum: a combined equity-plus-crypto fund ... is it just combing the crypto fund and the equity fund together and that's it"
- "can you put the solution prompt we finalised in projectB ai prompt just like what we did for project A please"

## What the assistant produced
A complete HD-scoped Part B plan documented in `AGENTS.md`:
- 12 funds (3 families × 4 methods) with walk-forward OOS backtest design
- Sentiment index (VADER baseline + extended lexicon) and sector index construction
- Before/after fusion comparison
- Innovation 1: Extended VADER finance lexicon (~50 finance terms with agent-assigned scores)
- Innovation 2: Sentiment-quintile event study with historical timeline — forward returns and % negative per quintile, plus annotated event chart showing Q1 returns cluster during stress periods (COVID, rate hikes, SVB)
- Streamlit app with 4 pages reading precomputed CSVs
- Key rules: no look-ahead, correct annualisation, app never recomputes backtests or VADER

## What was clarified
- "Combined" means one optimiser sees all 60 assets (50 stocks + 10 crypto) in a single 60×60 cov matrix — not merging two separate fund portfolios
- Equity-only = 50×50, Crypto-only = 10×10, Combined = 60×60
- Innovations cover the 30% Innovation criterion; 3 families × 4 methods cover the 15% Funds criterion at HD

## What I changed and why
- Chose quarterly rebalance (63 days) over monthly to keep the app lightweight and reduce solver runs
- Chose neutral=0 for no-headline days — aligns with the brief's explicit suggestion
- Kept risk-free rate at 0 for simplicity and stated in report

## Update: Innovation 2 enhanced with historical timeline
The user suggested enriching the quintile event study with a timeline showing Q1 forward returns across 2020-2023 with annotated market events (COVID crash, rate-hike selloff, SVB collapse). This shows the investor that negative returns cluster in stress periods rather than being uniform — the 65% negative rate is driven by specific events. Added to AGENTS.md as part of Innovation 2 (not a separate innovation).
