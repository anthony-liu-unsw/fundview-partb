"""Reproduce your Part B results. Run from the project root:

    python scripts/run_part_b.py
"""
import hashlib
import os
import pathlib
import shutil
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import etl, extend_vader, features, fusion, portfolios, quintile_event_study, sentiment

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "results" / "data"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"
CACHE_DIR = ROOT / "scratch" / "cache"


def _ensure_dirs():
    for d in (DATA_DIR, TABLES_DIR, FIGURES_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _score_cached(panel, analyzer, key: str) -> pd.DataFrame:
    """Score headlines, reusing a cached result if the panel is unchanged.

    VADER scoring of ~147k headlines is slow; the parquet cache lives in
    scratch/ (gitignored) so reruns are fast and the committed repo stays
    lean.
    """
    cache = CACHE_DIR / f"scores_{key}.parquet"
    if cache.exists():
        out = pd.read_parquet(cache)
        if len(out) == len(panel):
            return out
    out = sentiment.score_headlines(panel, analyzer)
    out.to_parquet(cache)
    return out


def _sector_index(scores, trading_calendar, ticker_sector) -> pd.DataFrame:
    """Build the lagged sector sentiment index from scored headlines."""
    ticker_day = sentiment.ticker_day_sentiment(scores, trading_calendar)
    return sentiment.sector_sentiment_index(ticker_day, ticker_sector)


def _clean_intermediates():
    """Remove gitignored intermediates so the folder stays zip-clean.

    The VADER scoring cache under scratch/ is regenerated on the next run, so
    a successful pipeline always leaves a hand-in-ready folder. Set
    FINS_KEEP_CACHE=1 to keep it for fast development re-runs.
    """
    if os.environ.get("FINS_KEEP_CACHE") == "1":
        return
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    for pycache in ROOT.rglob("__pycache__"):
        shutil.rmtree(pycache, ignore_errors=True)


def main():
    _ensure_dirs()

    # ── Station 1-2 foundation (reused from Part A) ────────────────────────
    eq_prices = etl.load_clean_equities()
    cr_prices = etl.load_clean_crypto()
    news = etl.load_clean_news()

    eq_returns = etl.compute_returns_equity(eq_prices)
    cr_returns = etl.compute_returns_crypto(cr_prices)
    combined = etl.build_combined_panel(eq_returns, cr_returns)

    trading_calendar = features._get_trading_calendar(eq_returns)
    headlines_mapped = features.map_headlines_to_trading_day(news, trading_calendar)

    print("equity prices :", eq_prices.shape, "| returns:", eq_returns.shape)
    print("crypto prices :", cr_prices.shape, "| returns:", cr_returns.shape)
    print("news raw      :", news.shape, "| mapped:", headlines_mapped.shape)
    print("combined panel:", combined.shape)

    # ── Station 3a: funds + out-of-sample backtest ─────────────────────────
    print("\nBuilding 12 funds (walk-forward OOS, window=252, rebalance=63)...")
    funds = portfolios.build_funds(eq_returns, cr_returns)

    fund_returns = pd.DataFrame(
        {name: f["returns"] for name, f in funds.items()}
    )
    fund_returns.to_csv(DATA_DIR / "fund_returns.csv", index_label="date")
    print("saved", DATA_DIR / "fund_returns.csv", fund_returns.shape)

    # long-form weights: fund, date, ticker, weight
    weight_rows = []
    for name, f in funds.items():
        w = f["weights"].reset_index().melt(
            id_vars="date", var_name="ticker", value_name="weight"
        )
        w["fund"] = name
        weight_rows.append(w)
    fund_weights = pd.concat(weight_rows, ignore_index=True)
    fund_weights = fund_weights[fund_weights["weight"] > 0]
    fund_weights.to_csv(DATA_DIR / "fund_weights.csv", index=False)
    print("saved", DATA_DIR / "fund_weights.csv", fund_weights.shape)

    # performance metrics table
    metric_rows = []
    for name, f in funds.items():
        m = f["metrics"]
        metric_rows.append({
            "fund": name,
            "family": f["family"],
            "method": f["method"],
            "periods_per_year": f["periods_per_year"],
            "first_oos_date": str(f["returns"].index[0].date()),
            "n_obs": m["n_obs"],
            "annualised_return": m["annualised_return"],
            "annualised_volatility": m["annualised_volatility"],
            "sharpe": m["sharpe"],
            "max_drawdown": m["max_drawdown"],
            "growth_of_1": m["growth_of_1"],
        })
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(TABLES_DIR / "performance_metrics.csv", index=False)
    print("saved", TABLES_DIR / "performance_metrics.csv")

    # sanity check: weights differ across methods (brief warns of solver stalls)
    first_date = fund_weights["date"].iloc[0]
    by_method = {}
    for method in portfolios.METHODS:
        funds_in = [n for n in funds if funds[n]["method"] == method]
        w1 = fund_weights[
            (fund_weights["date"] == first_date) & (fund_weights["fund"].isin(funds_in))
        ]
        by_method[method] = w1["ticker"].nunique()
    print("\nweights sanity check (first rebalance, distinct assets held per method):")
    for method, n_assets in by_method.items():
        print(f"  {method:14s}: {n_assets} assets held")

    # ── Station 3b: VADER sentiment (baseline vs extended lexicon) ─────────
    print("\nScoring headlines with VADER...")
    ticker_sector = eq_prices[["ticker", "sector"]].drop_duplicates()

    scores_base = _score_cached(
        headlines_mapped, sentiment.default_analyzer(), "baseline_vader"
    )
    lexicon_sig = hashlib.sha256(
        repr(extend_vader.FINANCE_LEXICON).encode()
    ).hexdigest()[:10]
    scores_ext = _score_cached(
        headlines_mapped, extend_vader.extended_analyzer(), f"extended_{lexicon_sig}"
    )

    # evidence: how the extended lexicon changes headline scores
    compare = extend_vader.compare_scores(scores_base, scores_ext)
    print(f"  headlines scored           : {compare['n']:,}")
    print(f"  neutral share base vs ext  : {compare['share_neutral_base']:.1%} vs "
          f"{compare['share_neutral_ext']:.1%}")
    print(f"  moved off neutral          : {compare['share_moved_from_neutral']:.1%}")
    print(f"  sign flips                 : {compare['share_sign_flips']:.1%}")
    print(f"  baseline-extended corr     : {compare['correlation']:.3f}")

    evidence = pd.DataFrame([
        {"metric": "neutral_share_baseline", "value": compare["share_neutral_base"]},
        {"metric": "neutral_share_extended", "value": compare["share_neutral_ext"]},
        {"metric": "moved_off_neutral", "value": compare["share_moved_from_neutral"]},
        {"metric": "moved_onto_neutral", "value": compare["share_moved_onto_neutral"]},
        {"metric": "sign_flips", "value": compare["share_sign_flips"]},
        {"metric": "pearson_correlation", "value": compare["correlation"]},
    ])
    evidence.to_csv(TABLES_DIR / "lexicon_evidence.csv", index=False)
    print("saved", TABLES_DIR / "lexicon_evidence.csv")

    # sector index, built from the (lagged, neutral-filled) ticker-day panel.
    # The required file is the EXTENDED index - the product analytic the app
    # shows; the baseline is kept for the before/after comparison.
    sector_index = _sector_index(scores_ext, trading_calendar, ticker_sector)
    sector_index.to_csv(DATA_DIR / "sector_sentiment_index.csv", index=False)
    print("saved", DATA_DIR / "sector_sentiment_index.csv", sector_index.shape)

    sector_index_base = _sector_index(scores_base, trading_calendar, ticker_sector)
    sector_index_base.to_csv(DATA_DIR / "sector_sentiment_index_baseline.csv", index=False)
    print("saved", DATA_DIR / "sector_sentiment_index_baseline.csv", sector_index_base.shape)

    # ── Station 3c: fusion - sentiment tilt on the Equity Max-Sharpe fund ──
    print("\nFusing sentiment into the Equity Max-Sharpe fund...")
    stock_sector = ticker_sector.set_index("ticker")["sector"]
    eq_matrix = portfolios.build_return_matrix(eq_returns)
    base_fund = funds["Equity Max Sharpe"]
    fused = fusion.fuse_fund(base_fund, eq_matrix, sector_index, stock_sector)

    fusion_rows = []
    for label, f in [("base", base_fund), ("fused", fused)]:
        m = f["metrics"]
        fusion_rows.append({
            "variant": label,
            "annualised_return": m["annualised_return"],
            "annualised_volatility": m["annualised_volatility"],
            "sharpe": m["sharpe"],
            "max_drawdown": m["max_drawdown"],
            "growth_of_1": m["growth_of_1"],
        })
    fusion_table = pd.DataFrame(fusion_rows)
    fusion_table.to_csv(TABLES_DIR / "fusion_comparison.csv", index=False)
    print("saved", TABLES_DIR / "fusion_comparison.csv")
    print(fusion_table.to_string(index=False))

    # ── Station 3d: Innovation 2 - sentiment-quintile event study ──────────
    print("\nSentiment-quintile event study...")
    ticker_day_ext = sentiment.ticker_day_sentiment(scores_ext, trading_calendar)
    study = quintile_event_study.build_study(ticker_day_ext, eq_matrix, stock_sector)
    study.to_csv(DATA_DIR / "quintile_study.csv", index=False)
    print("saved", DATA_DIR / "quintile_study.csv", study.shape)

    q_summary = quintile_event_study.quintile_summary(study)
    q_summary.to_csv(TABLES_DIR / "quintile_summary.csv", index=False)
    print("saved", TABLES_DIR / "quintile_summary.csv")
    print(q_summary.to_string(index=False))

    q_periods = quintile_event_study.period_summary(study)
    q_periods.to_csv(TABLES_DIR / "quintile_period_summary.csv", index=False)
    print("saved", TABLES_DIR / "quintile_period_summary.csv")
    print(q_periods.to_string(index=False))

    spread = quintile_event_study.long_short_spread(study, eq_matrix)
    spread.reset_index().to_csv(DATA_DIR / "long_short_spread.csv", index=False)
    print("saved", DATA_DIR / "long_short_spread.csv")

    q1 = q_summary[q_summary["quintile"] == 1].iloc[0]
    print(f"\nApp callout (from data): bottom-quintile sentiment stocks averaged "
          f"{q1['mean_fwd_3d']:+.2%} over 3 days overall, but this masks "
          f"stress-period clustering (see period summary above)")

    # Station 4 figures from the freshly written CSVs
    import make_figures
    make_figures.main()

    _clean_intermediates()
    print("\nCleaned scratch/cache and __pycache__ - folder is ready to zip.")


if __name__ == "__main__":
    main()
