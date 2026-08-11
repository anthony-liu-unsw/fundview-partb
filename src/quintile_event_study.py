"""Innovation 2 - sentiment-quintile event study with historical timeline.

The sector index aggregates away the cross-section, so this study looks
at the cross-section directly: each day the 50 stocks are ranked by their
(lagged, extended-lexicon) sentiment into five quintiles, and we measure
whether extreme sentiment predicts forward returns.

Look-ahead safety: the ticker-day sentiment is already lagged one trading
day (it reflects headlines up to t-1 only), so acting on day t uses only
past information. Forward returns are measured over the next k trading
days starting at day t.

Outputs for the report and app:
- quintile_summary: mean forward 1d/3d/5d return and % negative per
  quintile
- timeline: the most-negative-quintile (Q1) stock-days over time with
  their forward 3d returns, annotated with major market events, showing
  that negative forward returns cluster in stress periods
- long_short_spread: cumulative return of a hypothetical long-Q5 /
  short-Q1 daily-rebalanced strategy
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Major market events (for the timeline annotations).
EVENTS: list[tuple[str, str]] = [
    ("2020-02-19", "COVID-19 sell-off begins"),
    ("2020-03-23", "COVID crash low (Fed rescue)"),
    ("2021-01-27", "Retail-mania peak (GME etc.)"),
    ("2022-06-16", "2022 bear-market low"),
    ("2022-09-21", "Rate-hike selloff (Sep 2022)"),
    ("2023-03-10", "SVB collapse"),
]

# Named stress windows for the Q1 event-study breakdown.
PERIOD_WINDOWS: list[tuple[str, str, str]] = [
    ("COVID early sell-off", "2020-02-19", "2020-03-06"),
    ("COVID crash", "2020-03-09", "2020-03-31"),
    ("Rate-hike selloff", "2022-09-06", "2022-09-30"),
    ("SVB collapse", "2023-03-06", "2023-03-24"),
]


def forward_returns(returns_matrix: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Cumulative return over the next `horizon` trading days at each date.

    Result at date t is prod((1+r) over [t, t+horizon-1]) - 1, computed
    as the sum of log returns (rolling sums are available in pandas).
    """
    log_ret = np.log1p(returns_matrix)
    fwd_log = log_ret.iloc[::-1].rolling(horizon, min_periods=horizon).sum().iloc[::-1]
    return np.expm1(fwd_log)


def build_study(
    ticker_day: pd.DataFrame,
    returns_matrix: pd.DataFrame,
    ticker_sector: pd.Series,
) -> pd.DataFrame:
    """Combine lagged ticker-day sentiment, forward returns, and sector.

    Returns a long frame [date, ticker, sector, sentiment, fwd_1d,
    fwd_3d, fwd_5d, quintile] for every ticker-day with both a sentiment
    value and price history. Quintiles are per-day rank quintiles (robust
    to ties at 0), 1 = most negative, 5 = most positive.
    """
    study = ticker_day.copy()
    study["sector"] = study["ticker"].map(ticker_sector)
    for horizon in (1, 3, 5):
        fwd = forward_returns(returns_matrix, horizon)
        key = f"fwd_{horizon}d"
        study[key] = study.set_index(["date", "ticker"]).index.map(
            lambda dt: _lookup(fwd, dt)
        )
    study = study.dropna(subset=["fwd_1d", "fwd_3d", "fwd_5d"])

    rank_pct = study.groupby("date")["sentiment"].rank(pct=True)
    study["quintile"] = np.ceil(rank_pct * 5).astype(int).clip(1, 5)
    return study.reset_index(drop=True)


def _lookup(frame: pd.DataFrame, key) -> float:
    """Return frame value at a (date, ticker) pair, or NaN."""
    try:
        return frame.at[key]
    except (KeyError, ValueError):
        return np.nan


def quintile_summary(study: pd.DataFrame) -> pd.DataFrame:
    """Mean forward 1d/3d/5d return and % negative per quintile."""
    rows = []
    for q, grp in study.groupby("quintile"):
        rows.append({
            "quintile": int(q),
            "n_ticker_days": len(grp),
            "mean_fwd_1d": grp["fwd_1d"].mean(),
            "mean_fwd_3d": grp["fwd_3d"].mean(),
            "mean_fwd_5d": grp["fwd_5d"].mean(),
            "pct_negative_3d": (grp["fwd_3d"] < 0).mean(),
        })
    return pd.DataFrame(rows).sort_values("quintile").reset_index(drop=True)


def period_summary(study: pd.DataFrame, windows=None) -> pd.DataFrame:
    """Q1 (most-negative sentiment) forward 3d return within each named
    stress window vs the rest of the sample.

    Shows that negative Q1 forward returns cluster in stress periods,
    even when the full-sample average is unremarkable.
    """
    q1 = study[study["quintile"] == 1].copy()
    rows = []
    rest_mask = pd.Series(True, index=q1.index)

    for name, start, end in windows or PERIOD_WINDOWS:
        in_win = (q1["date"] >= start) & (q1["date"] <= end)
        sub = q1[in_win]
        rest_mask &= ~in_win
        rows.append(_period_row(name, sub))

    rows.append(_period_row("Rest of sample", q1[rest_mask]))
    return pd.DataFrame(rows)


def _period_row(name: str, sub: pd.DataFrame) -> dict:
    return {
        "period": name,
        "n_ticker_days": len(sub),
        "mean_fwd_3d": sub["fwd_3d"].mean(),
        "pct_negative_3d": (sub["fwd_3d"] < 0).mean(),
    }


def long_short_spread(study: pd.DataFrame, returns_matrix: pd.DataFrame) -> pd.Series:
    """Cumulative return of a daily long-Q5 / short-Q1 strategy.

    Each day the quintile-5 names are long and quintile-1 names short,
    equal-weighted within each leg, using that day's returns (membership
    is from the lagged sentiment, so no look-ahead).
    """
    q = study.pivot_table(
        index="date", columns="ticker", values="quintile"
    ).reindex(returns_matrix.index)
    ret = returns_matrix.reindex(q.index)

    q5 = (q == 5).astype(float)
    q1 = (q == 1).astype(float)
    r_long = (ret * q5).sum(axis=1) / q5.sum(axis=1)
    r_short = (ret * q1).sum(axis=1) / q1.sum(axis=1)
    spread = r_long - r_short
    return (1.0 + spread).cumprod().rename("long_q5_short_q1")
