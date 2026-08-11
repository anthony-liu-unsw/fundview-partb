"""Generate all report figures (Station 4) from precomputed results/ CSVs.

Run from the project root:

    python scripts/make_figures.py

Every figure is a self-contained PNG in results/figures/, styled with the
shared fins theme. Inputs are the CSV outputs of scripts/run_part_b.py.
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.quintile_event_study import EVENTS, PERIOD_WINDOWS

from fintools.figures import apply_theme, save_figure

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "results" / "data"
TABLES_DIR = ROOT / "results" / "tables"
FIGURES_DIR = ROOT / "results" / "figures"

apply_theme("paper")

FAMILIES = ["Equity", "Crypto", "Combined"]
METHODS = ["Max Sharpe", "Min Variance", "Risk Parity", "Equal Weight"]
METHOD_KEYS = {m: m.lower().replace(" ", "_") for m in METHODS}
METHOD_COLORS = {
    "Max Sharpe": "#0F5499",
    "Min Variance": "#0D7680",
    "Risk Parity": "#F2B701",
    "Equal Weight": "#6F4E7C",
}
FAMILY_COLORS = {
    "Equity": "#0F5499",
    "Crypto": "#0D7680",
    "Combined": "#990F3D",
}
MARKETS = ["Equity", "Crypto"]


def _load(path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def _load_fund_returns() -> pd.DataFrame:
    return _load(DATA_DIR / "fund_returns.csv")


def _fund_metadata() -> pd.DataFrame:
    return _load(TABLES_DIR / "performance_metrics.csv")


def fig_fund_growth() -> plt.Figure:
    """Growth of $1 per fund, one panel per asset family."""
    fr = _load_fund_returns()
    growth = (1.0 + fr.set_index("date")).cumprod()
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    for ax, fam in zip(axes, FAMILIES, strict=False):
        cols = [c for c in growth.columns if c.startswith(fam)]
        for c in cols:
            method = c.split(" ", 1)[1]
            ax.plot(growth.index, growth[c], label=method, linewidth=1.4,
                    color=METHOD_COLORS[method])
        ax.set_title(f"{fam} funds - growth of $1 (out-of-sample)", fontsize=11)
        ax.set_ylabel("Growth of $1")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Date")
    fig.suptitle("Out-of-sample fund performance by family", fontsize=13)

    return fig


def fig_fund_risk_adjusted() -> plt.Figure:
    """Sharpe ratio and max drawdown, grouped by family and method."""
    pm = _fund_metadata()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (metric, ylabel) in zip(axes, [("sharpe", "Sharpe ratio"),
                                           ("max_drawdown", "Max drawdown")], strict=False):
        width = 0.22
        for i, fam in enumerate(FAMILIES):
            sub = pm[pm["family"] == fam]
            vals = [sub.loc[sub["method"] == METHOD_KEYS[m], metric].iloc[0] for m in METHODS]
            ax.bar([np.arange(4) + (i - 1) * width][0], vals, width=width,
                   label=fam, color=FAMILY_COLORS[fam])
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(METHODS, rotation=15, ha="right")
        ax.set_ylabel(ylabel)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Risk-adjusted comparison of the 12 funds", fontsize=13)

    return fig


def fig_fund_weights_heatmap() -> plt.Figure:
    """Current weights per fund as a ticker x fund heatmap."""
    w = _load(DATA_DIR / "fund_weights.csv")
    last = w.loc[w.groupby("fund")["date"].idxmax()]
    piv = last.pivot_table(index="ticker", columns="fund", values="weight").fillna(0)
    piv = piv.reindex(sorted(piv.index, key=lambda t: (t.endswith("-USD"), t)))
    fig, ax = plt.subplots(figsize=(12, 11))
    im = ax.imshow(piv.values, aspect="auto", cmap="viridis", vmin=0, vmax=piv.values.max())
    ax.set_xticks(np.arange(len(piv.columns)), piv.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(piv.index)), piv.index, fontsize=7)
    cbar = fig.colorbar(im, ax=ax, shrink=0.6)
    cbar.set_label("Weight")
    n_eq = sum(not t.endswith("-USD") for t in piv.index)
    ax.axhline(n_eq - 0.5, color="white", linewidth=1.2)
    ax.set_title("Current portfolio weights by fund "
                 "(dashed line separates equity / crypto)", fontsize=11)

    return fig


def _sector_panel() -> pd.DataFrame:
    ext = _load(DATA_DIR / "sector_sentiment_index.csv")
    base = _load(DATA_DIR / "sector_sentiment_index_baseline.csv")
    ext = ext.rename(columns={"sentiment": "extended"})
    base = base.rename(columns={"sentiment": "baseline"})
    return ext.merge(base, on=["date", "sector"], how="outer").sort_values("date")


def fig_sector_index() -> plt.Figure:
    """Sector sentiment index: baseline vs extended cross-sector mean + dispersion."""
    panel = _sector_panel()
    mean = panel.groupby("date")[["baseline", "extended"]].mean().rolling(21).mean()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    ax1.plot(mean.index, mean["baseline"], label="Baseline VADER", color="#6B625C", linewidth=1.2)
    ax1.plot(mean.index, mean["extended"], label="Extended lexicon", color="#990F3D", linewidth=1.2)
    ax1.set_title("Cross-sector mean sentiment index (21-day rolling) - baseline vs extended")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    for sec in panel["sector"].dropna().unique():
        sub = panel[panel["sector"] == sec].dropna(subset=["extended"])
        ax2.plot(sub["date"], sub["extended"].rolling(21).mean(), label=sec, linewidth=1.0)
    ax2.set_title("Sector sentiment index by sector - extended lexicon (21-day rolling)")
    ax2.set_xlabel("Date")
    ax2.legend(fontsize=6.5, ncol=2)
    ax2.grid(True, alpha=0.3)
    fig.suptitle("Sector sentiment index, Jan 2020 - Dec 2023", fontsize=13)

    return fig


def fig_sector_heatmap() -> plt.Figure:
    """Monthly mean sector sentiment (extended) as a heatmap."""
    panel = _sector_panel()
    ext = panel.pivot_table(index="sector", columns="date", values="extended")
    monthly = ext.T.resample("ME").mean().T
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(monthly.values, aspect="auto", cmap="RdBu_r", vmin=-0.2, vmax=0.2)
    ax.set_yticks(np.arange(len(monthly.index)), monthly.index, fontsize=8)
    n = len(monthly.columns)
    tick_idx = np.linspace(0, n - 1, 8).astype(int)
    ax.set_xticks(tick_idx, [d.strftime("%b %Y") for d in monthly.columns[tick_idx]], fontsize=8)
    cbar = fig.colorbar(im, ax=ax, shrink=0.6)
    cbar.set_label("Mean extended sentiment")
    ax.set_title("Monthly mean sector sentiment (extended lexicon), "
                 "Jan 2020 - Dec 2023", fontsize=11)

    return fig


def fig_lexicon_evidence() -> tuple[plt.Figure, pd.DataFrame]:
    """How the extended lexicon changes headline scores."""
    ev = _load(TABLES_DIR / "lexicon_evidence.csv").set_index("metric")["value"]
    rows = ["neutral_share_baseline", "neutral_share_extended",
            "moved_off_neutral", "moved_onto_neutral",
            "sign_flips", "pearson_correlation"]
    ev = ev.reindex(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    neutral_vals = [ev["neutral_share_baseline"], ev["neutral_share_extended"]]
    axes[0].bar(["Baseline", "Extended"], neutral_vals,
                color=["#6B625C", "#990F3D"], width=0.5)
    axes[0].set_title("Share of headlines scored exactly neutral")
    axes[0].set_ylabel("Share of 146,830 headlines")
    axes[0].set_ylim(0, 0.6)
    for i, v in enumerate(neutral_vals):
        axes[0].text(i, v + 0.01, f"{v:.1%}", ha="center", fontsize=9)
    reclass = [ev["moved_off_neutral"], ev["moved_onto_neutral"], ev["sign_flips"]]
    axes[1].bar(["Moved off\nneutral", "Moved onto\nneutral", "Sign\nflips"],
                reclass, color=["#0D7680", "#8C6D31", "#D56F3E"], width=0.5)
    axes[1].set_title("Headlines the extended lexicon re-classifies")
    axes[1].set_ylim(0, 0.08)
    for i, v in enumerate(reclass):
        axes[1].text(i, v + 0.001, f"{v:.1%}", ha="center", fontsize=9)
    fig.suptitle("Extended finance lexicon: evidence on reclassification", fontsize=13)

    return fig, ev.to_frame().reset_index()


def fig_quintile_returns() -> plt.Figure:
    """Forward returns by sentiment quintile, with % negative overlay."""
    q = _load(TABLES_DIR / "quintile_summary.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(5)
    width = 0.25
    series = [
        ("mean_fwd_1d", "fwd 1d", METHOD_COLORS["Max Sharpe"]),
        ("mean_fwd_3d", "fwd 3d", METHOD_COLORS["Min Variance"]),
        ("mean_fwd_5d", "fwd 5d", METHOD_COLORS["Equal Weight"]),
    ]
    for i, (col, lab, color) in enumerate(series):
        ax.bar(x + (i - 1) * width, q[col] * 100, width=width, label=lab, color=color)
    ax.set_xticks(x, [f"Q{int(v)}" for v in q["quintile"]])
    ax.set_ylabel("Mean forward return (%)")
    ax.set_xlabel("Sentiment quintile (Q1 = most negative news, Q5 = most positive)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(x, q["pct_negative_3d"] * 100, "o-", color="#990F3D", label="% negative fwd 3d")
    ax2.set_ylabel("% negative fwd 3d", color="#990F3D")
    ax2.tick_params(axis="y", labelcolor="#990F3D")
    fig.suptitle("Forward returns by sentiment quintile (Jan 2020 - Dec 2023)", fontsize=13)

    return fig


def fig_quintile_timeline() -> plt.Figure:
    """Q1 (most-negative sentiment) ticker-day forward 3d returns over time."""
    study = _load(DATA_DIR / "quintile_study.csv")
    q1 = study[study["quintile"] == 1].copy()
    daily = q1.groupby("date")["fwd_3d"].mean()
    roll = daily.rolling(21).mean()
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for name, start, end in PERIOD_WINDOWS:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#990F3D", alpha=0.12)
    ax.scatter(q1["date"], q1["fwd_3d"] * 100, s=4, alpha=0.18, color="#6B625C",
               label="Q1 ticker-day fwd 3d return")
    ax.plot(roll.index, roll * 100, color="#0F5499", linewidth=1.6,
            label="21-day rolling mean of daily Q1 mean")
    ax.axhline(0, color="black", linewidth=0.8)
    for dt, label in EVENTS:
        ax.axvline(pd.Timestamp(dt), color="#990F3D", linestyle="--", linewidth=1.0)
        ax.annotate(label, (pd.Timestamp(dt), ax.get_ylim()[1]),
                    xytext=(4, -4), textcoords="offset points", fontsize=7.5,
                    rotation=90, va="top", color="#990F3D")
    ax.set_xlabel("Date")
    ax.set_ylabel("Forward 3-day return (%)")
    ax.set_title("Worst-sentiment (Q1) stock-day forward returns: "
                 "negative clusters in stress periods", fontsize=11)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)

    return fig


def fig_long_short() -> plt.Figure:
    """Cumulative growth of the long-Q5 / short-Q1 strategy."""
    ls = _load(DATA_DIR / "long_short_spread.csv").dropna()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(ls["date"], ls["long_q5_short_q1"], color="#0F5499", linewidth=1.4)
    ax.axhline(1.0, color="black", linewidth=0.8)
    ax.set_ylabel("Growth of $1")
    ax.set_xlabel("Date")
    ax.set_title("Cumulative return of daily long-Q5 / short-Q1 strategy "
                 "(Jan 2020 - Dec 2023)", fontsize=11)
    ax.grid(True, alpha=0.3)

    return fig


def fig_fund_drawdown() -> plt.Figure:
    """Drawdown of the best-performing funds, with stress periods shaded."""
    fr = _load_fund_returns()
    funds = ["Combined Max Sharpe", "Equity Max Sharpe"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for ax, fund in zip(axes, funds, strict=False):
        g = (1.0 + fr[fund]).cumprod()
        dd = g / g.cummax() - 1.0
        ax.fill_between(dd.index, dd, 0, color="#990F3D", alpha=0.55)
        for _, start, end in PERIOD_WINDOWS:
            ax.axvspan(pd.Timestamp(start), pd.Timestamp(end),
                       color="#D56F3E", alpha=0.12)
        ax.set_title(f"{fund} - drawdown", fontsize=10)
        ax.set_ylabel("Drawdown")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Date")
    fig.suptitle("Out-of-sample drawdown (shaded: major stress windows)",
                 fontsize=13)
    return fig


def fig_weights_over_time() -> plt.Figure:
    """Holdings over time for two funds, top assets as stacked areas."""
    w = _load(DATA_DIR / "fund_weights.csv")
    funds = ["Combined Max Sharpe", "Combined Risk Parity"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, fund in zip(axes, funds, strict=False):
        sub = w[w["fund"] == fund]
        piv = sub.pivot_table(index="date", columns="ticker", values="weight").fillna(0)
        top = piv.mean().sort_values(ascending=False).index[:8]
        others = piv[[c for c in piv.columns if c not in top]].sum(axis=1)
        plot = piv[list(top)].copy()
        plot["Other"] = others
        plot = plot / plot.sum(axis=1).values[:, None]
        ax.stackplot(plot.index, *[plot[c] for c in plot.columns],
                     labels=plot.columns, colors=_top_colors(plot.columns), alpha=0.9)
        ax.set_title(f"{fund} - weights across rebalances", fontsize=10)
        ax.set_ylabel("Weight")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=6.5, ncol=4, loc="upper left")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Date")
    fig.suptitle("Portfolio weights over time (per-rebalance target weights)",
                 fontsize=13)
    return fig


def _top_colors(labels):
    palette = ["#0F5499", "#990F3D", "#0D7680", "#F2B701", "#6F4E7C",
               "#D56F3E", "#4C78A8", "#8C6D31", "#B8AEA7"]
    return palette[: len(labels)]


def fig_fusion() -> plt.Figure:
    """Fusion before/after: base vs sentiment-tilted Equity Max-Sharpe fund."""
    fc = _load(TABLES_DIR / "fusion_comparison.csv")
    fc = fc.set_index("variant")
    metrics = ["annualised_return", "sharpe", "max_drawdown", "growth_of_1"]
    labels = ["Ann. return", "Sharpe", "Max drawdown", "Growth of $1"]
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.2))
    for ax, m, lab in zip(axes, metrics, labels, strict=False):
        vals = [fc.loc[base, m] for base in ["base", "fused"]]
        ax.bar(["Base", "Fused"], vals, color=["#6B625C", "#990F3D"], width=0.5)
        ax.set_title(lab, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Fusion: Equity Max-Sharpe fund with sentiment sector tilt (+/-5%)", fontsize=13)

    return fig


FIGURES = [
    ("fund_growth.png", fig_fund_growth),
    ("fund_risk_adjusted.png", fig_fund_risk_adjusted),
    ("fund_weights_heatmap.png", fig_fund_weights_heatmap),
    ("fund_drawdown.png", fig_fund_drawdown),
    ("fund_weights_over_time.png", fig_weights_over_time),
    ("sector_index_baseline_vs_extended.png", fig_sector_index),
    ("sector_sentiment_heatmap.png", fig_sector_heatmap),
    ("lexicon_evidence.png", fig_lexicon_evidence),
    ("quintile_forward_returns.png", fig_quintile_returns),
    ("quintile_timeline.png", fig_quintile_timeline),
    ("long_short_cumulative.png", fig_long_short),
    ("fusion_before_after.png", fig_fusion),
]


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGURES:
        result = fn()
        if isinstance(result, tuple):
            fig, _ = result
        else:
            fig = result
        out = save_figure(fig, FIGURES_DIR / name)
        plt.close(fig)
        print("saved", out)


if __name__ == "__main__":
    main()
