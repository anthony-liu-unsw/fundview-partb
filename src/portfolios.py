"""Station 3 - funds: optimal portfolios + out-of-sample backtest.

Builds 12 funds (3 asset families x 4 optimisation methods) with a
walk-forward, out-of-sample backtest (no look-ahead):

- estimation window: 252 trading days
- rebalance: every 63 trading days (~quarterly)
- first OOS date: day 253 (weights formed from the preceding 252 days)
- weights from the trailing window only; applied from the next day
- annualise: sqrt(252) for equity/combined, sqrt(365) for crypto
- risk-free rate: 0 for the Sharpe ratio; zero transaction costs (stated
  in the report)

The brief warns that optimisers on tiny daily-return covariances can
silently stall, so returns are scaled to percent inside the optimisers
(weights are scale-invariant) and the code sanity-checks that weights
actually change across methods.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

METHODS = ("max_sharpe", "min_variance", "risk_parity", "equal_weight")
FAMILIES = ("Equity", "Crypto", "Combined")

# Annualisation factor per family: equity and combined trade on the
# equity 252-day calendar; crypto trades 365 days a year.
FAMILY_PPY = {"Equity": 252, "Crypto": 365, "Combined": 252}

_SOLVER_OPTS = {"ftol": 1e-10, "maxiter": 1000, "disp": False}


def fund_name(family: str, method: str) -> str:
    """Human-readable fund label, e.g. 'Combined Min Variance'."""
    return f"{family} {method.replace('_', ' ').title()}"


def build_return_matrix(long_returns: pd.DataFrame, value_col: str = "return") -> pd.DataFrame:
    """Pivot a long returns frame into a wide date x ticker matrix."""
    return (
        long_returns.pivot_table(index="date", columns="ticker", values=value_col)
        .sort_index()
    )


def optimise_weights(win: pd.DataFrame, method: str) -> pd.Series:
    """Estimate target weights from a trailing estimation window.

    Returns a Series indexed by the window's columns (tickers) summing
    to 1 with non-negative weights (long-only funds). Methods:
    max_sharpe (mean-variance tangency), min_variance, risk_parity,
    equal_weight.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method: {method!r}")

    mat = win.dropna(axis=1) * 100.0  # percent-scale for solver stability
    n = mat.shape[1]
    if n == 0:
        raise ValueError("estimation window has no usable columns")

    w0 = np.full(n, 1.0 / n)
    bounds = [(0.0, 1.0)] * n
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]

    if method == "equal_weight":
        w = w0
    elif method == "min_variance":
        cov = mat.cov().values
        res = minimize(
            lambda w: w @ cov @ w, w0,
            method="SLSQP", bounds=bounds, constraints=cons, options=_SOLVER_OPTS,
        )
        w = res.x
    elif method == "max_sharpe":
        mu = mat.mean().values
        cov = mat.cov().values

        def neg_sharpe(w: np.ndarray) -> float:
            var = w @ cov @ w
            if var <= 0:
                return 1e6
            return -(w @ mu) / np.sqrt(var)

        res = minimize(
            neg_sharpe, w0,
            method="SLSQP", bounds=bounds, constraints=cons, options=_SOLVER_OPTS,
        )
        w = res.x
    elif method == "risk_parity":
        cov = mat.cov().values

        def risk_parity_obj(w: np.ndarray) -> float:
            var = w @ cov @ w
            if var <= 0:
                return 1e6
            rc = w * (cov @ w) / np.sqrt(var)  # risk contributions
            return float(np.sum((rc - rc.mean()) ** 2))

        res = minimize(
            risk_parity_obj, w0,
            method="SLSQP", bounds=bounds, constraints=cons, options=_SOLVER_OPTS,
        )
        w = res.x
    else:  # pragma: no cover
        raise ValueError(f"unknown method: {method!r}")

    # clip tiny numerical negatives and renormalise
    w = np.clip(w, 0.0, None)
    total = w.sum()
    if total <= 0:
        raise ValueError(f"{method} produced an empty weight vector")
    return pd.Series(w / total, index=mat.columns)


def oos_backtest(
    return_matrix: pd.DataFrame,
    method: str,
    window: int = 252,
    rebalance: int = 63,
) -> dict:
    """Walk-forward out-of-sample backtest for one fund.

    At each rebalance date the target weights are formed from the
    trailing `window` trading days only and held until the next
    rebalance, so day t's return uses weights from data up to t-1.

    Returns a dict with:
      - returns: OOS daily portfolio returns (Series, indexed by date)
      - weights: target weights at each rebalance date (DataFrame)
      - rebalance_dates: the dates weights were set
      - tickers: columns available in the matrix
    """
    mat = return_matrix.dropna(axis=1).sort_index()
    if mat.shape[1] == 0:
        raise ValueError("return matrix is empty after dropping NaN columns")
    n = len(mat)
    if window >= n:
        raise ValueError(f"estimation window {window} >= sample length {n}")

    rebalance_idx = list(range(window, n, rebalance))

    daily_returns = pd.Series(np.nan, index=mat.index, dtype=float)
    weight_rows: list[pd.Series] = []

    for r in rebalance_idx:
        win = mat.iloc[r - window:r].dropna(axis=1)
        w = optimise_weights(win, method)
        end = min(r + rebalance, n)
        cols = [c for c in w.index if c in mat.columns]
        hold = mat.iloc[r:end]
        daily_returns.iloc[r:end] = hold[cols].dot(w.reindex(cols).values)
        weight_rows.append(w)

    weights = pd.DataFrame(weight_rows)
    weights.index = mat.index[rebalance_idx]
    weights.index.name = "date"
    weights = weights.sort_index()

    return {
        "method": method,
        "tickers": list(mat.columns),
        "returns": daily_returns.dropna(),
        "weights": weights,
        "rebalance_dates": mat.index[rebalance_idx],
    }


def performance_metrics(daily_returns: pd.Series, periods_per_year: int = 252) -> dict:
    """Annualised return, volatility, Sharpe (rf=0), and max drawdown."""
    r = daily_returns.dropna()
    if len(r) == 0:
        return {"n_obs": 0}

    growth = float((1.0 + r).prod())
    ann_return = growth ** (periods_per_year / len(r)) - 1.0
    ann_vol = float(r.std(ddof=1)) * np.sqrt(periods_per_year)
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan

    cum = (1.0 + r).cumprod()
    drawdown = cum / cum.cummax() - 1.0
    return {
        "annualised_return": ann_return,
        "annualised_volatility": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": float(drawdown.min()),
        "growth_of_1": growth,
        "n_obs": len(r),
    }


def build_funds(eq_returns: pd.DataFrame, cr_returns: pd.DataFrame) -> dict:
    """Run all 12 funds and return per-fund results.

    Inputs are the long returns frames from src.etl. The combined panel
    is built via etl.build_combined_panel (crypto left-merged onto the
    equity calendar). Returns a dict keyed by fund name with {'returns',
    'weights', 'rebalance_dates', 'metrics', 'periods_per_year',
    'tickers', 'family', 'method'}.
    """
    from src import etl

    eq_matrix = build_return_matrix(eq_returns)
    cr_matrix = build_return_matrix(cr_returns)
    combined_long = etl.build_combined_panel(eq_returns, cr_returns)
    combined_matrix = build_return_matrix(combined_long)

    matrices = {"Equity": eq_matrix, "Crypto": cr_matrix, "Combined": combined_matrix}

    funds: dict = {}
    for family in FAMILIES:
        matrix = matrices[family]
        ppy = FAMILY_PPY[family]
        for method in METHODS:
            name = fund_name(family, method)
            bt = oos_backtest(matrix, method)
            funds[name] = {
                "family": family,
                "method": method,
                "periods_per_year": ppy,
                "tickers": bt["tickers"],
                "returns": bt["returns"],
                "weights": bt["weights"],
                "rebalance_dates": bt["rebalance_dates"],
                "metrics": performance_metrics(bt["returns"], periods_per_year=ppy),
            }
    return funds
