# CLAUDE.md — Claude Code instructions (z5364313_projectB)

## How I used Claude Code

I first completed AGENTS.md and worked through the assignment design together
with Claude. Once the solution plan in AGENTS.md was finalised, I used Claude
Code to implement the code, run verification checks, and review the submission.

## Corrections I made

Claude flagged that `.DS_Store` files were not being removed automatically
before zipping, which would cause the hand-in check to fail. I asked Claude
to fix this so the cleanup runs automatically whenever the folder is zipped.

## Rules I gave Claude

- Follow the solution plan in AGENTS.md exactly.
- No look-ahead bias in any backtest: weights must use only past data.
- Annualise with sqrt(252) for equity and combined funds, sqrt(365) for crypto.
- The deployed app must never import nltk or recompute backtests — read
  precomputed CSVs from results/ only.
- Report the fusion result honestly, even if it underperforms the base fund.
