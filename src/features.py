"""Station 2 - Feature engineering and text assembly (reused from Part A).

Reuses the validated Part A foundation: returns, descriptive statistics,
and headline text assembly.  No sentiment scoring, no portfolio
optimisation — those are Station 3 in Part B.
"""
from __future__ import annotations

import pandas as pd

# ── descriptive statistics ───────────────────────────────────────────────

def descriptive_stats_returns(
    eq_returns: pd.DataFrame,
    cr_returns: pd.DataFrame,
) -> pd.DataFrame:
    """Summarise returns by asset class.

    Required output table: mean, volatility (std), min, max, skew.
    Saved as results/tables/descriptive_stats_returns.csv.
    """
    records = []
    for label, df in [("Equity", eq_returns), ("Crypto", cr_returns)]:
        r = df["return"]
        records.append({
            "Asset Class": label,
            "Mean (daily, %)": round(r.mean() * 100, 4),
            "Volatility (daily, %)": round(r.std() * 100, 4),
            "Min (%)": round(r.min() * 100, 4),
            "Max (%)": round(r.max() * 100, 4),
            "Skewness": round(r.skew(), 4),
            "Kurtosis": round(r.kurtosis(), 4),
            "Count": len(r),
        })
    return pd.DataFrame(records)


def headline_sector_distribution(news: pd.DataFrame) -> pd.DataFrame:
    """Headline count distribution by sector with percentages."""
    sector_counts = news["sector"].value_counts().reset_index()
    sector_counts.columns = ["Sector", "Headlines"]
    total = sector_counts["Headlines"].sum()
    sector_counts["Percentage"] = (sector_counts["Headlines"] / total * 100).round(2)
    return sector_counts


def descriptive_stats_by_sector_and_ticker(
    eq_returns: pd.DataFrame,
    cr_returns: pd.DataFrame,
) -> pd.DataFrame:
    """Descriptive stats broken down by equity sector and by crypto ticker."""
    records = []

    # Equity by sector
    for sector in sorted(eq_returns["sector"].unique()):
        r = eq_returns[eq_returns["sector"] == sector]["return"]
        records.append({
            "Group": f"Equity - {sector}",
            "Mean (daily, %)": round(r.mean() * 100, 4),
            "Volatility (daily, %)": round(r.std() * 100, 4),
            "Min (%)": round(r.min() * 100, 4),
            "Max (%)": round(r.max() * 100, 4),
            "Skewness": round(r.skew(), 4),
            "Kurtosis": round(r.kurtosis(), 4),
            "Count": len(r),
        })

    # Crypto by ticker
    for ticker in sorted(cr_returns["ticker"].unique()):
        r = cr_returns[cr_returns["ticker"] == ticker]["return"]
        records.append({
            "Group": f"Crypto - {ticker}",
            "Mean (daily, %)": round(r.mean() * 100, 4),
            "Volatility (daily, %)": round(r.std() * 100, 4),
            "Min (%)": round(r.min() * 100, 4),
            "Max (%)": round(r.max() * 100, 4),
            "Skewness": round(r.skew(), 4),
            "Kurtosis": round(r.kurtosis(), 4),
            "Count": len(r),
        })

    return pd.DataFrame(records)


# ── headline text assembly (Station 2) ───────────────────────────────────

def _get_trading_calendar(eq_returns: pd.DataFrame) -> pd.Series:
    """Return sorted unique equity trading dates."""
    return pd.Series(sorted(eq_returns["date"].unique()), name="date")


def map_headlines_to_trading_day(
    headlines: pd.DataFrame,
    trading_calendar: pd.Series,
) -> pd.DataFrame:
    """Map each headline to its equity trading day.

    Rules (from brief):
      - Same day if it IS a trading day.
      - Otherwise the NEXT trading day.
    Keeps raw headline text intact — no stopword removal (VADER
    needs them). No sentiment scoring (Part B).
    """
    cal = pd.DataFrame({"trade_date": trading_calendar}).sort_values("trade_date")
    df = headlines.copy()

    # Use merge_asof with direction="forward" to map each headline
    # date to the next trading day (or same day if it is one).
    # Need to sort both by date.
    df_sorted = df.sort_values("date")
    cal_sorted = cal.sort_values("trade_date")

    df_mapped = pd.merge_asof(
        df_sorted,
        cal_sorted,
        left_on="date",
        right_on="trade_date",
        direction="forward",
    )
    df_mapped = df_mapped.dropna(subset=["trade_date"]).reset_index(drop=True)
    df_mapped["trade_date"] = pd.to_datetime(df_mapped["trade_date"])
    return df_mapped


def headline_daily_counts(headlines_mapped: pd.DataFrame) -> pd.DataFrame:
    """Count headlines per trading day (for descriptive analysis)."""
    return (
        headlines_mapped.groupby("trade_date")
        .size()
        .reset_index(name="headline_count")
        .sort_values("trade_date")
    )


def headline_sector_counts(headlines_mapped: pd.DataFrame) -> pd.DataFrame:
    """Count headlines per sector per trading day."""
    return (
        headlines_mapped.groupby(["trade_date", "sector"])
        .size()
        .reset_index(name="headline_count")
        .sort_values(["trade_date", "sector"])
    )


# ── text descriptive analysis (counting, not scoring) ────────────────────

# Finance-oriented sentiment-bearing word lists for counting.
# This is DESCRIPTIVE (Part A) — counting vocabulary, not scoring
# sentiment. The actual VADER scoring is Part B.
_BULLISH_WORDS = {
    "up", "gain", "gains", "rose", "rise", "rises", "rising",
    "positive", "surge", "surges", "surged", "rally", "rallies",
    "rallied", "bullish", "outperform", "outperformed", "beat",
    "beats", "upgrade", "upgrades", "upgraded", "growth", "strong",
    "strength", "profit", "profits", "profitable", "record",
    "high", "higher", "boost", "boosted", "boosts", "soar",
    "soars", "soared", "jump", "jumps", "jumped", "breakout",
    "breakthrough", "innovation", "launch", "launches", "launched",
    "expansion", "expand", "expanding", "momentum", "optimistic",
    "confidence", "confident", "opportunity", "opportunities",
}

_BEARISH_WORDS = {
    "down", "fall", "falls", "fell", "fallen", "dropped", "drop",
    "drops", "decline", "declines", "declined", "negative",
    "plunge", "plunges", "plunged", "crash", "crashes", "crashed",
    "bearish", "underperform", "underperformed", "miss", "misses",
    "missed", "downgrade", "downgrades", "downgraded", "loss",
    "losses", "weak", "weakness", "weaknesses", "low", "lower",
    "cut", "cuts", "cutting", "slump", "slumps", "slumped",
    "tumble", "tumbles", "tumbled", "selloff", "sell-off",
    "volatile", "volatility", "risk", "risks", "risky",
    "uncertainty", "uncertain", "concern", "concerns", "concerned",
    "default", "defaults", "bankruptcy", "layoff", "layoffs",
    "firing", "investigation", "investigations", "probe",
    "lawsuit", "lawsuits", "penalty", "penalties", "fine",
}


def count_sentiment_words(text: str) -> dict:
    """Count bullish and bearish words in a headline string.

    Pure word-count, no scoring — descriptive only (Part A).
    """
    words = set(text.lower().split())
    bullish = sum(1 for w in words if w in _BULLISH_WORDS)
    bearish = sum(1 for w in words if w in _BEARISH_WORDS)
    return {"bullish_words": bullish, "bearish_words": bearish}


def headline_sentiment_word_counts(
    headlines_mapped: pd.DataFrame,
) -> pd.DataFrame:
    """Add bullish/bearish word counts per headline (descriptive only).

    Returns DataFrame with columns: trade_date, ticker, sector,
    title, bullish_words, bearish_words.
    """
    df = headlines_mapped.copy()
    word_counts = df["title"].apply(count_sentiment_words)
    df["bullish_words"] = word_counts.apply(lambda x: x["bullish_words"])
    df["bearish_words"] = word_counts.apply(lambda x: x["bearish_words"])
    return df[["trade_date", "ticker", "sector", "title",
               "bullish_words", "bearish_words"]].reset_index(drop=True)


def daily_sentiment_word_totals(
    word_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate bullish/bearish word counts per day across all headlines."""
    return (
        word_df.groupby("trade_date")[["bullish_words", "bearish_words"]]
        .sum()
        .reset_index()
        .sort_values("trade_date")
    )
