"""Station 3 (extension) - fuse sentiment into the equity funds.

A naive but principled fusion: at each rebalance the Equity Max-Sharpe
target weights are tilted toward the top-3 sentiment sectors (+5% weight
factor) and away from the bottom-3 (-5%), then renormalised. The sector
sentiment used is the LAGGED index (built from headlines up to t-1), so
the tilt is look-ahead safe: both the portfolio weights and the tilt are
in the information set at the start of the holding period.

The effect is measured before vs after (metrics and growth of $1). An
honest negative result is fine - the report must state whether the tilt
added value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import portfolios

TILT = 0.05   # +/-5% weight factor on top/bottom sentiment sectors
TOP_K = 3     # number of sectors to overweight / underweight


def tilt_weights(
    weights: pd.Series,
    sentiment_scores: pd.Series,
    stock_sector: pd.Series,
    tilt: float = TILT,
    k: int = TOP_K,
) -> pd.Series:
    """Tilt portfolio weights toward the top-k sentiment sectors.

    weights: Series indexed by ticker (sums to 1).
    sentiment_scores: Series indexed by sector (lagged sentiment at the
    rebalance date).
    stock_sector: ticker -> sector mapping.
    """
    top = set(sentiment_scores.nlargest(k).index)
    bottom = set(sentiment_scores.nsmallest(k).index)

    factors = []
    for ticker in weights.index:
        sector = stock_sector[ticker]
        if sector in top:
            factors.append(1.0 + tilt)
        elif sector in bottom:
            factors.append(1.0 - tilt)
        else:
            factors.append(1.0)

    tilted = weights * pd.Series(factors, index=weights.index)
    tilted = tilted.clip(lower=0.0)
    total = tilted.sum()
    if total <= 0:
        raise ValueError("tilt produced an empty weight vector")
    return tilted / total


def fuse_fund(
    fund: dict,
    equity_returns: pd.DataFrame,
    sentiment_index: pd.DataFrame,
    stock_sector: pd.Series,
    tilt: float = TILT,
    k: int = TOP_K,
) -> dict:
    """Re-run an equity fund's backtest with the sentiment tilt applied.

    fund: result dict from portfolios.build_funds (needs 'weights',
    'rebalance_dates').
    equity_returns: wide date x ticker equity returns.
    sentiment_index: lagged sector sentiment long frame [date, sector,
    sentiment].
    Returns a dict like portfolios.build_funds entries: tilted 'returns',
    'weights', and 'metrics'.
    """
    weights_at_rebal = fund["weights"]
    rebal = fund["rebalance_dates"]
    s_wide = sentiment_index.pivot_table(
        index="date", columns="sector", values="sentiment"
    ).sort_index()
    sector_map = stock_sector.to_dict()

    daily = pd.Series(np.nan, index=equity_returns.index, dtype=float)
    tilted_rows = []

    for i, rdate in enumerate(rebal):
        end = rebal[i + 1] if i + 1 < len(rebal) else equity_returns.index[-1]
        # rebalance dates are on the trading calendar, so the lagged sector
        # sentiment is available that day (headlines up to t-1 only)
        scores = s_wide.loc[rdate] if rdate in s_wide.index else s_wide.iloc[-1]

        tilted = tilt_weights(weights_at_rebal.loc[rdate], scores, sector_map, tilt=tilt, k=k)
        mask = (equity_returns.index >= rdate) & (equity_returns.index <= end)
        cols = [c for c in tilted.index if c in equity_returns.columns]
        daily.loc[mask] = equity_returns.loc[mask, cols].dot(tilted.reindex(cols).values)
        tilted_rows.append(tilted)

    tilted_weights = pd.DataFrame(tilted_rows)
    tilted_weights.index = rebal
    tilted_weights.index.name = "date"

    oos = daily.dropna()
    return {
        "returns": oos,
        "weights": tilted_weights,
        "metrics": portfolios.performance_metrics(oos, periods_per_year=252),
    }
