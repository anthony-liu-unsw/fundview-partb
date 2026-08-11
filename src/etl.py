"""Station 1 - ETL: load and clean the data (reused from Part A).

Reuses the validated Part A foundation: load raw data through
src.data_access, run integrity checks (missing-date audit, duplicate
check, outlier screen on returns), compute returns within each panel,
then left-merge crypto onto the equity trading calendar.

Part B builds on this clean foundation — no sentiment scoring or
portfolio optimisation happens here.
"""
from __future__ import annotations

import pandas as pd

from src import data_access

# ── helpers ──────────────────────────────────────────────────────────────

def _normalise_dates(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    """Ensure date column is tz-naive datetime64[ns] (price calendar standard)."""
    if pd.api.types.is_datetime64_any_dtype(df[col]):
        df = df.copy()
        if df[col].dt.tz is not None:
            df[col] = df[col].dt.tz_localize(None)
        # Normalise to ns resolution so merge_asof keys match
        df[col] = df[col].astype("datetime64[ns]")
    return df


def _missing_date_audit(
    df: pd.DataFrame,
    date_col: str = "date",
    ticker_col: str = "ticker",
) -> dict:
    """Return dict with missing-date info per ticker.

    Checks for gaps in the date range for each ticker against the
    expected full trading calendar (union of all ticker dates).
    """
    all_dates = pd.to_datetime(sorted(df[date_col].unique()))
    results = {}
    for ticker, grp in df.groupby(ticker_col):
        present = set(grp[date_col].unique())
        missing = sorted(set(all_dates) - present)
        results[ticker] = {
            "total_expected": len(all_dates),
            "present": len(present),
            "missing": len(missing),
            "missing_dates": missing[:5],  # sample
        }
    return results


def _duplicate_check_prices(df: pd.DataFrame) -> dict:
    """Check for duplicate (ticker, date) rows in price data."""
    n_before = len(df)
    dups = df[df.duplicated(subset=["ticker", "date"], keep=False)]
    return {
        "total_rows": n_before,
        "duplicate_rows": len(dups),
        "duplicate_sets": dups.groupby(["ticker", "date"]).size().to_dict(),
    }


def _outlier_screen(
    returns: pd.DataFrame,
    ret_col: str = "return",
    n_sigma: float = 4.0,
) -> pd.DataFrame:
    """Flag return observations beyond n_sigma standard deviations.

    Flags are kept as an `outlier` column — observations are NOT
    dropped, only documented (brief says keep and explain).
    """
    df = returns.copy()
    mu = df[ret_col].mean()
    sigma = df[ret_col].std()
    df["outlier"] = (df[ret_col] - mu).abs() > n_sigma * sigma
    return df


# ── load + clean ─────────────────────────────────────────────────────────

def load_clean_equities() -> pd.DataFrame:
    """Load equity prices and run integrity checks.

    Returns clean frame with tz-naive dates. Integrity findings are
    stored on the module for later reporting.
    """
    df = data_access.load_equity_prices()
    df = _normalise_dates(df)
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # checks
    missing = _missing_date_audit(df)
    dup_info = _duplicate_check_prices(df)
    total_missing = sum(v["missing"] for v in missing.values())
    max_missing_ticker = max(missing, key=lambda k: missing[k]["missing"])

    # store for reporting
    load_clean_equities.audit = {
        "shape": df.shape,
        "date_range": (df["date"].min(), df["date"].max()),
        "tickers": df["ticker"].nunique(),
        "sectors": df["sector"].nunique() if "sector" in df else None,
        "missing_date_count": total_missing,
        "most_missing_ticker": max_missing_ticker,
        "most_missing_count": missing[max_missing_ticker]["missing"],
        "duplicate_rows": dup_info["duplicate_rows"],
        "provenance": "data_access.load_equity_prices → tz-normalised → sorted",
    }
    return df


def load_clean_crypto() -> pd.DataFrame:
    """Load crypto prices, cap at 2023-12-31, run checks.

    Returns clean frame. 10 stray rows dated 2024-01-01 are excluded
    (per DATA_GUIDE: 'cap your sample at 2023-12-31').
    """
    df = data_access.load_crypto_prices()
    df = _normalise_dates(df)
    df = df[df["date"] <= "2023-12-31"].copy()
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    missing = _missing_date_audit(df)
    dup_info = _duplicate_check_prices(df)
    total_missing = sum(v["missing"] for v in missing.values())

    load_clean_crypto.audit = {
        "shape": df.shape,
        "date_range": (df["date"].min(), df["date"].max()),
        "tickers": df["ticker"].nunique(),
        "rows_excluded_2024": 10,
        "missing_date_count": total_missing,
        "duplicate_rows": dup_info["duplicate_rows"],
        "provenance": "data_access.load_crypto_prices → tz-normalised → capped 2023-12-31 → sorted",
    }
    return df


def load_clean_news() -> pd.DataFrame:
    """Load headlines, dedup on ticker+date+title.

    Keeps raw headline text intact — no stopword removal, no
    sentiment scoring (Part B).
    """
    df = data_access.load_news_headlines()
    df = _normalise_dates(df)
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    n_before = len(df)
    # dedup on ticker + date + title (brief: "check for exact duplicate
    # headlines on ticker, date, and title")
    df = df.drop_duplicates(subset=["ticker", "date", "title"], keep="first")
    n_dups = n_before - len(df)

    load_clean_news.audit = {
        "shape_raw": (n_before, df.shape[1]),
        "shape_clean": df.shape,
        "duplicates_removed": n_dups,
        "date_range": (df["date"].min(), df["date"].max()),
        "tickers": df["ticker"].nunique(),
        "provenance": "data_access.load_news_headlines → tz-normalised → "
                       "deduped on ticker+date+title → sorted",
    }
    return df


# ── returns + merge ──────────────────────────────────────────────────────

def compute_returns_equity(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily returns from adjClose per ticker.

    Returns long DataFrame with [ticker, date, return, sector].
    Outliers are flagged but kept.
    """
    df = df.sort_values(["ticker", "date"]).copy()
    df["return"] = df.groupby("ticker")["adjClose"].transform("pct_change")
    df = df.dropna(subset=["return"]).reset_index(drop=True)
    df = _outlier_screen(df, ret_col="return")
    cols = ["ticker", "date", "return", "sector", "outlier", "adjClose", "volume"]
    return df[[c for c in cols if c in df.columns]]


def compute_returns_crypto(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily returns from adjClose per ticker (365-day calendar).

    Compute BEFORE merging to equity dates (brief: 'compute first,
    then merge').
    """
    df = df.sort_values(["ticker", "date"]).copy()
    df["return"] = df.groupby("ticker")["adjClose"].transform("pct_change")
    df = df.dropna(subset=["return"]).reset_index(drop=True)
    df = _outlier_screen(df, ret_col="return")
    cols = ["ticker", "date", "return", "outlier", "adjClose", "volume"]
    return df[[c for c in cols if c in df.columns]]


def build_combined_panel(
    eq_returns: pd.DataFrame,
    cr_returns: pd.DataFrame,
) -> pd.DataFrame:
    """Left-merge crypto returns onto equity trading calendar.

    Correct order: compute returns within each panel first, then
    left-merge crypto returns onto the equity dates. This drops
    weekend-only crypto moves (intended — a fund on equity days
    cannot trade on weekend crypto moves).
    """
    eq_dates = sorted(eq_returns["date"].unique())
    eq_calendar = pd.DataFrame({"date": eq_dates})

    cr_wide = cr_returns.pivot_table(
        index="date", columns="ticker", values="return"
    ).reset_index()

    # align crypto returns to equity trading calendar
    cr_aligned = eq_calendar.merge(cr_wide, on="date", how="left")

    # melt back to long
    cr_aligned = cr_aligned.melt(
        id_vars=["date"], var_name="ticker", value_name="return"
    ).dropna(subset=["return"]).reset_index(drop=True)
    cr_aligned["asset_class"] = "crypto"

    eq_returns["asset_class"] = "equity"
    combined = pd.concat([eq_returns, cr_aligned], ignore_index=True)
    combined = combined.sort_values(["date", "ticker"]).reset_index(drop=True)
    return combined


# ── provenance summary ───────────────────────────────────────────────────

def dataset_inventory() -> pd.DataFrame:
    """Build the required dataset-inventory table.

    Saved as results/tables/dataset_inventory.csv.
    """
    rows = []
    for name, aud in [
        ("equity_prices", getattr(load_clean_equities, "audit", {})),
        ("crypto_prices", getattr(load_clean_crypto, "audit", {})),
        ("news_headlines", getattr(load_clean_news, "audit", {})),
    ]:
        shape = aud.get("shape", aud.get("shape_clean", (0, 0)))
        dr = aud.get("date_range", (None, None))
        rows.append({
            "Dataset": name,
            "Rows": shape[0],
            "Columns": shape[1],
            "Date Start": str(dr[0]) if dr[0] else "",
            "Date End": str(dr[1]) if dr[1] else "",
            "Frequency": (
                "daily (252d)" if "equity" in name
                else "daily (365d)" if "crypto" in name else "daily"
            ),
            "Tickers": aud.get("tickers", ""),
            "Provenance": aud.get("provenance", ""),
        })
    return pd.DataFrame(rows)
