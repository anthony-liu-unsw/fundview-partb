"""Station 3 - sentiment model and sector index from news headlines.

Scores the Part A headline panel with VADER, aggregates to a daily
per-ticker score, lags by one trading day to avoid look-ahead, and
builds an equal-weight sector index.

Design choices (stated in the report):
- headline text is kept intact — VADER relies on casing, punctuation
  and negation words, so nothing is stripped
- ticker-days with no headlines are treated as neutral (0): a retail
  investor who hears no news takes no action
- the signal is lagged by one trading day, so day t's decision uses
  only sentiment from day t-1 or earlier (a Monday headline, aligned
  to Monday, is first usable for Tuesday's trade)
- VADER needs a one-time nltk.download('vader_lexicon'); that is a
  build step here, never part of the deployed app
"""
from __future__ import annotations

import pandas as pd


def _ensure_vader_lexicon() -> None:
    """One-time build step: make sure the VADER lexicon is available."""
    import nltk

    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon")


def default_analyzer():
    """Return a standard VADER SentimentIntensityAnalyzer."""
    _ensure_vader_lexicon()
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()


def score_headlines(panel: pd.DataFrame, analyzer=None) -> pd.DataFrame:
    """Score each headline's compound sentiment with VADER.

    panel: headlines mapped to trading days (features.
    map_headlines_to_trading_day) with columns trade_date, ticker,
    sector, title. analyzer: a SentimentIntensityAnalyzer; defaults to
    standard VADER (pass an extended one for the lexicon innovation).
    """
    if analyzer is None:
        analyzer = default_analyzer()
    df = panel.copy()
    df["compound"] = df["title"].apply(
        lambda t: analyzer.polarity_scores(str(t))["compound"]
    )
    # keep the raw headline date so headline rows can be matched exactly
    return df[["date", "trade_date", "ticker", "sector", "title", "compound"]].reset_index(
        drop=True
    )


def ticker_day_sentiment(
    scores: pd.DataFrame,
    trading_calendar: pd.Series,
) -> pd.DataFrame:
    """Daily per-ticker mean compound, on the full trading calendar,
    lagged by one trading day.

    Returns a long frame [date, ticker, sentiment] covering every
    ticker-trading-day in the sample; no-headline days are neutral (0).
    """
    tickers = sorted(scores["ticker"].unique())
    daily = (
        scores.groupby(["trade_date", "ticker"])["compound"]
        .mean()
        .unstack()
        .reindex(columns=tickers)
    )

    cal = pd.DatetimeIndex(pd.to_datetime(sorted(trading_calendar)))
    daily = daily.reindex(cal).shift(1).fillna(0.0)

    out = daily.stack().rename("sentiment").reset_index()
    out.columns = ["date", "ticker", "sentiment"]
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


def sector_sentiment_index(
    ticker_day: pd.DataFrame,
    ticker_sector: pd.DataFrame,
) -> pd.DataFrame:
    """Equal-weight ticker-day sentiment within each sector.

    ticker_sector: a [ticker, sector] mapping (e.g. the distinct pairs
    from the clean equity prices). Returns a long frame [date, sector,
    sentiment] covering every sector-trading-day.
    """
    ts = ticker_sector.set_index("ticker")["sector"].to_dict()
    td = ticker_day.copy()
    td["sector"] = td["ticker"].map(ts)

    idx = (
        td.groupby(["date", "sector"])["sentiment"]
        .mean()
        .reset_index()
        .rename(columns={"sentiment": "sentiment"})
    )
    return idx.sort_values(["date", "sector"]).reset_index(drop=True)
