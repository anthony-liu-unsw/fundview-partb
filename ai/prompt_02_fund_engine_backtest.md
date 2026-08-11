# Prompt log 02 — Fund engine and out-of-sample backtest

## What I wanted
Build the 12 funds (3 families × 4 methods) with a walk-forward, out-of-sample
backtest and write the required result files.

## Prompt(s)
- "build the fund engine with the four optimisation methods and run the
  walk-forward out-of-sample backtest"
- "write the required outputs: fund_returns, fund_weights, performance_metrics"
- "use window 252, rebalance 63, risk-free 0, and annualise equity with
  sqrt(252) and crypto with sqrt(365)"

## What the assistant produced
`src/portfolios.py` (max_sharpe / min_variance / risk_parity / equal_weight
using SLSQP), `scripts/run_part_b.py` wiring, and
`results/data/fund_returns.csv` (1208×12), `results/data/fund_weights.csv`
(5062×4) and `results/tables/performance_metrics.csv`.

## What was wrong or risky
- Returns were computed on the raw price scale (~1e-4 per day); the solver
  treated them as noise and max-Sharpe/risk-parity weights were unstable.
- Crypto Max-Sharpe concentrated into roughly 2 of 10 assets with an almost
  flat Sharpe and a −90% drawdown — plausible but needed a check, not blind
  acceptance.
- Risk of look-ahead if the estimation window was not strictly trailing.

## What I changed and why
- Scaled returns by 100 before optimisation for solver stability (documented
  in the module).
- Verified the window/rebalance cycle: each OOS day uses only the prior
  252-day window; rebalance every 63 days; first OOS date is day 253.
- Kept the crypto concentration as an honest, reported finding rather than
  "fixing" it, and confirmed annualisation used sqrt(365) for crypto panels.
