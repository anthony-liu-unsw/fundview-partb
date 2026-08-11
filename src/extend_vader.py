"""Innovation 1 - extended VADER finance lexicon.

Plain VADER is tuned for general social-media text: about half of finance
headlines score neutral (compound 0.0), many of them false neutrals that
plain VADER cannot see because its lexicon lacks finance vocabulary
("beats", "misses", "downgrade", "bullish"). The brief explicitly flags
this and suggests extending VADER's lexicon via your agent.

This module:
- defines ~60 finance terms with agent-assigned valences in [-4, 4]
  (VADER's native valence scale), commented so each assignment can be
  defended in the report
- patches a standard SentimentIntensityAnalyzer with the merged lexicon
- provides comparison helpers (% moved from neutral, sign flips,
  correlation) that evidence the before/after change

Single tokens only: VADER splits on whitespace/punctuation, so
multi-word phrases are out of scope and the raw headline text is kept
intact.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import sentiment

# Valence in VADER's [-4, 4] intensity scale. A few terms already exist in
# VADER (e.g. "fear", "loss"); overriding them with finance-specific values
# is intentional and consistent with our design.
FINANCE_LEXICON: dict[str, float] = {
    # ── positive: earnings / analyst action ──────────────────────────────
    "beat": 3.4,           # "beat earnings estimates" - unambiguously good
    "beats": 3.4,
    "topped": 3.2,         # "topped expectations"
    "exceed": 2.6,         # "exceeded guidance"
    "exceeded": 2.6,
    "outperform": 3.3,     # analyst rating
    "outperformed": 3.4,
    "outperforms": 3.4,
    "outperformance": 3.3,
    "upgrade": 3.0,        # analyst upgrade
    "upgraded": 3.0,
    "upgrades": 3.0,
    "buyback": 2.2,        # share buyback supports price
    "buybacks": 2.2,
    # ── positive: market tone ────────────────────────────────────────────
    "bullish": 3.2,
    "bull": 2.4,
    "rally": 3.0,
    "rallied": 3.0,
    "rallies": 3.0,
    "surge": 2.9,
    "surged": 2.9,
    "surges": 2.9,
    "soar": 3.0,
    "soared": 3.0,
    "soars": 3.0,
    "spiked": 2.3,         # price spike on news
    "record": 2.2,         # "record high"
    "momentum": 1.5,
    "tailwind": 2.0,
    "tailwinds": 2.0,
    "profitable": 2.5,
    "profitability": 2.4,
    # ── negative: earnings / analyst action ──────────────────────────────
    "miss": -3.4,          # "missed estimates" - unambiguously bad
    "misses": -3.4,
    "missed": -3.4,
    "underperform": -3.3,  # analyst rating
    "underperformed": -3.4,
    "underperforms": -3.4,
    "downgrade": -3.0,
    "downgraded": -3.0,
    "downgrades": -3.0,
    "layoffs": -2.6,
    "layoff": -2.6,
    "headwind": -2.0,
    "headwinds": -2.0,
    # ── negative: market tone ────────────────────────────────────────────
    "bearish": -3.2,
    "bear": -2.4,
    "slump": -2.8,
    "slumped": -2.8,
    "slumps": -2.8,
    "plunge": -3.0,
    "plunged": -3.0,
    "plunges": -3.0,
    "tumble": -2.8,
    "tumbled": -2.8,
    "tumbles": -2.8,
    "crash": -3.5,
    "crashed": -3.5,
    "crashes": -3.5,
    "selloff": -3.0,
    "selloffs": -3.0,
    "weakness": -2.0,
    "volatile": -1.7,      # finance context: elevated risk is a drag
    "volatility": -1.7,
    # ── negative: corporate / regulatory ─────────────────────────────────
    "lawsuit": -2.9,
    "lawsuits": -2.9,
    "sued": -3.0,
    "investigation": -2.4,
    "probe": -2.0,
    "probed": -2.0,
    "penalty": -2.5,
    "penalties": -2.5,
    "fined": -2.6,
    "bankruptcy": -3.6,
    "bankrupt": -3.6,
    "default": -3.0,
    "defaults": -3.0,
    "uncertain": -1.4,
    "uncertainty": -1.5,
    "cautious": -1.2,
    "warns": -1.6,
    "warned": -1.6,
    "warning": -1.3,
}


def extended_analyzer():
    """Standard VADER analyzer patched with the finance lexicon."""
    analyzer = sentiment.default_analyzer()
    for word, valence in FINANCE_LEXICON.items():
        # The installed nltk expects scalar valences (not [intensity, std] lists).
        analyzer.lexicon[word] = float(valence)
    return analyzer


def compare_scores(baseline: pd.DataFrame, extended: pd.DataFrame) -> dict:
    """Quantify how the extended lexicon changes the per-headline scores.

    Both inputs are scored frames from sentiment.score_headlines with
    columns date, trade_date, ticker, title, compound. Returns the share
    that moved off neutral, the sign-flip rate, and the correlation.
    """
    merged = baseline[["date", "ticker", "title", "compound"]].merge(
        extended[["date", "ticker", "title", "compound"]],
        on=["date", "ticker", "title"],
        suffixes=("_base", "_ext"),
    )
    n = len(merged)
    if n == 0:
        return {}

    base = merged["compound_base"]
    ext = merged["compound_ext"]
    moved_from_neutral = (base == 0.0) & (ext != 0.0)
    moved_onto_neutral = (base != 0.0) & (ext == 0.0)
    sign_flip = (base != 0.0) & (ext != 0.0) & (np.sign(base) != np.sign(ext))

    return {
        "n": n,
        "share_neutral_base": float((base == 0.0).mean()),
        "share_neutral_ext": float((ext == 0.0).mean()),
        "share_moved_from_neutral": float(moved_from_neutral.mean()),
        "share_moved_onto_neutral": float(moved_onto_neutral.mean()),
        "share_sign_flips": float(sign_flip.mean()),
        "correlation": float(base.corr(ext)),
    }
