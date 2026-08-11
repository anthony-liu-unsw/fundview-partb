"""FundView - FINS3645 Part B investment dashboard.

Run locally:   streamlit run streamlit_app.py
Deploy:        push to a public GitHub repo, connect on share.streamlit.io
               with entrypoint streamlit_app.py (brief App. D).

The app ONLY reads precomputed CSVs under results/ - no backtests and no
sentiment scoring run at runtime, so the free tier cold-starts quickly.
"""
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "results" / "data"
TABLES = ROOT / "results" / "tables"

st.set_page_config(
    page_title="FundView - Systematic Funds & Sentiment",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
    initial_sidebar_state="expanded",
)

C = {
    "maroon": "#990F3D",
    "blue": "#0F5499",
    "teal": "#0D7680",
    "gold": "#F2B701",
    "purple": "#6F4E7C",
    "orange": "#D56F3E",
    "slate": "#4C78A8",
    "brown": "#8C6D31",
    "charcoal": "#262A33",
    "muted": "#6B625C",
    "cream": "#FDF1E6",
}
FAMILIES = ["Equity", "Crypto", "Combined"]
METHODS = ["Max Sharpe", "Min Variance", "Risk Parity", "Equal Weight"]

st.markdown(
    f"""
    <style>
    :root {{
        --cream: {C["cream"]}; --charcoal: {C["charcoal"]};
        --maroon: {C["maroon"]}; --blue: {C["blue"]};
    }}
    .stApp {{ background-color: var(--cream); }}
    html, body, [class*="css"] {{
        color: var(--charcoal);
        font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    }}
    .block-container {{ padding-top: 1.5rem; padding-bottom: 3rem; }}
    h1, h2, h3 {{ color: var(--maroon); }}
    .fundview-hero {{
        background: linear-gradient(100deg, {C["maroon"]}, {C["blue"]});
        color: #FFFFFF; padding: 1.1rem 1.4rem; border-radius: 10px;
        margin-bottom: 1.2rem;
    }}
    .fundview-hero h1 {{ color: #FFFFFF; margin: 0 0 0.15rem 0; }}
    .fundview-hero p {{ margin: 0; color: #F2E9DF; }}
    div[data-testid="stMetric"] {{
        background-color: #FFFFFF; border: 1px solid #E2D8CF;
        border-radius: 8px; padding: 0.6rem 0.8rem;
    }}
    .small-note {{ color: {C["muted"]}; font-size: 0.85rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ── data loading (precomputed CSVs only) ─────────────────────────────────

@st.cache_data(show_spinner="Loading fund data...")
def load_fund_returns() -> pd.DataFrame:
    df = pd.read_csv(DATA / "fund_returns.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")


@st.cache_data(show_spinner="Loading fund weights...")
def load_fund_weights() -> pd.DataFrame:
    df = pd.read_csv(DATA / "fund_weights.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(show_spinner="Loading metrics...")
def load_metrics() -> pd.DataFrame:
    return pd.read_csv(TABLES / "performance_metrics.csv")


@st.cache_data(show_spinner="Loading sentiment...")
def load_sector_index() -> pd.DataFrame:
    ext = pd.read_csv(DATA / "sector_sentiment_index.csv")
    base = pd.read_csv(DATA / "sector_sentiment_index_baseline.csv")
    ext = ext.rename(columns={"sentiment": "extended"})
    base = base.rename(columns={"sentiment": "baseline"})
    df = ext.merge(base, on=["date", "sector"], how="outer")
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(show_spinner="Loading quintile study...")
def load_quintiles() -> pd.DataFrame:
    return pd.read_csv(DATA / "quintile_study.csv", parse_dates=["date"])


@st.cache_data(show_spinner="Loading long/short strategy...")
def load_long_short() -> pd.DataFrame:
    df = pd.read_csv(DATA / "long_short_spread.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.dropna()


def load_csv_or_none(path: pathlib.Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


# ── plotting helpers ─────────────────────────────────────────────────────

def _style_ax(ax):
    ax.grid(True, alpha=0.3, color="#E2D8CF")
    ax.set_facecolor("#FFFFFF")


def growth_of_one(fr: pd.DataFrame, fund: str) -> pd.Series:
    return (1.0 + fr[fund]).cumprod()


def drawdown(fr: pd.DataFrame, fund: str) -> pd.Series:
    g = growth_of_one(fr, fund)
    return g / g.cummax() - 1.0


# ── sidebar ──────────────────────────────────────────────────────────────

st.sidebar.markdown(
    "### FundView\n<span class='small-note'>Systematic funds + "
    "news sentiment (FINS3645 Part B)</span>",
    unsafe_allow_html=True,
)
page = st.sidebar.radio(
    "Navigate",
    ["Dashboard", "Fund Detail", "Sentiment Analytics", "Allocation Tool"],
)
st.sidebar.markdown(
    "<span class='small-note'>All exhibits computed out-of-sample "
    "(252-day window, 63-day rebalance). Sentiment: extended VADER "
    "lexicon, 1-day lagged.</span>",
    unsafe_allow_html=True,
)


# ── pages ────────────────────────────────────────────────────────────────

def page_dashboard():
    st.markdown(
        '<div class="fundview-hero"><h1>FundView</h1>'
        "<p>12 out-of-sample systematic funds across equities, crypto "
        "and a combined multi-asset universe - powered by headline "
        "sentiment.</p></div>",
        unsafe_allow_html=True,
    )
    fr = load_fund_returns()
    pm = load_metrics()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Funds", len(pm))
    c2.metric("Out-of-sample period",
              f"{fr.index[0].date()} - {fr.index[-1].date()}")
    best = pm.loc[pm["sharpe"].idxmax()]
    c3.metric("Best Sharpe", f"{best['sharpe']:.2f}",
              help=f"{best['fund']} (out-of-sample, rf=0)")
    c4.metric("Crypto max drawdown",
              f"{pm.loc[pm['family'] == 'Crypto', 'max_drawdown'].min():.0%}",
              help="Max-Sharpe crypto fund - a reminder of strategy risk")

    st.subheader("Compare the 12 funds")
    family = st.multiselect("Asset families", FAMILIES, default=FAMILIES)
    cols = [c for c in fr.columns if any(c.startswith(f) for f in family)]
    if cols:
        g = (1.0 + fr[cols]).cumprod()
        fig, ax = plt.subplots(figsize=(11, 5))
        for col in cols:
            ax.plot(g.index, g[col], label=col, linewidth=1.3)
        _style_ax(ax)
        ax.set_ylabel("Growth of $1")
        ax.set_title("Growth of $1 across funds (out-of-sample)")
        ax.legend(fontsize=7.5, ncol=3)
        st.pyplot(fig)

    st.subheader("Risk-adjusted metrics")
    view = pm[["fund", "family", "method", "annualised_return",
               "annualised_volatility", "sharpe", "max_drawdown",
               "growth_of_1"]].sort_values("sharpe", ascending=False)
    view = view.rename(columns={
        "fund": "Fund", "family": "Family", "method": "Method",
        "annualised_return": "Ann. return", "annualised_volatility": "Ann. vol",
        "sharpe": "Sharpe", "max_drawdown": "Max drawdown",
        "growth_of_1": "Growth of $1",
    })
    st.dataframe(
        view.style.format({
            "Ann. return": "{:.2%}", "Ann. vol": "{:.2%}",
            "Sharpe": "{:.2f}", "Max drawdown": "{:.2%}",
            "Growth of $1": "{:.2f}",
        }),
        width="stretch",
    )
    st.markdown(
        "<span class='small-note'>Annualisation: sqrt(252) for equity "
        "and combined funds, sqrt(365) for crypto. Risk-free rate 0; "
        "zero transaction costs.</span>",
        unsafe_allow_html=True,
    )


def page_fund_detail():
    fr = load_fund_returns()
    pm = load_metrics()
    w = load_fund_weights()

    st.subheader("Fund fact sheet")
    fund = st.selectbox("Fund", list(fr.columns))
    meta = pm[pm["fund"] == fund].iloc[0]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Annualised return", f"{meta['annualised_return']:.2%}")
    c2.metric("Annualised vol", f"{meta['annualised_volatility']:.2%}")
    c3.metric("Sharpe", f"{meta['sharpe']:.2f}")
    c4.metric("Max drawdown", f"{meta['max_drawdown']:.2%}")
    c5.metric("Growth of $1", f"{meta['growth_of_1']:.2f}")

    col_l, col_r = st.columns(2)
    with col_l:
        g = growth_of_one(fr, fund)
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        ax.plot(g.index, g, color=C["blue"], linewidth=1.5)
        _style_ax(ax)
        ax.set_ylabel("Growth of $1")
        ax.set_title(f"{fund} - growth of $1")
        st.pyplot(fig)
    with col_r:
        dd = drawdown(fr, fund)
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        ax.fill_between(dd.index, dd, 0, color=C["maroon"], alpha=0.55)
        _style_ax(ax)
        ax.set_ylabel("Drawdown")
        ax.set_title(f"{fund} - drawdown")
        st.pyplot(fig)

    st.markdown("#### Current holdings")
    last_w = w[w["fund"] == fund].sort_values("date").drop_duplicates("ticker", keep="last")
    last_w = last_w[last_w["weight"] > 1e-6].sort_values("weight", ascending=False)
    fig, ax = plt.subplots(figsize=(11, max(3.0, 0.28 * len(last_w) + 1.0)))
    ax.barh(last_w["ticker"], last_w["weight"], color=C["teal"])
    _style_ax(ax)
    ax.set_xlabel("Weight")
    ax.set_title(f"Current weights of {fund} "
                 f"({len(last_w)} holdings, latest rebalance)")
    st.pyplot(fig)
    st.dataframe(
        last_w[["ticker", "weight"]].style.format({"weight": "{:.2%}"}),
        width="stretch",
        height=min(420, 32 * len(last_w) + 40),
    )


def page_sentiment():
    st.subheader("Sentiment analytics")
    st.markdown(
        "<span class='small-note'>Headlines scored with VADER plus an "
        "extended finance lexicon; scores are 1 trading day lagged; "
        "no-headline days are treated as neutral. Sample: "
        "146,830 headlines, Jan 2020 - Dec 2023.</span>",
        unsafe_allow_html=True,
    )

    tab_index, tab_lexicon, tab_quintile = st.tabs(
        ["Sector sentiment index", "Lexicon evidence", "Quintile event study"]
    )

    with tab_index:
        idx = load_sector_index()
        sectors = sorted(idx["sector"].dropna().unique())
        sel = st.multiselect("Sectors", sectors, default=sectors[:4])
        roll = st.slider("Rolling window (days)", 5, 60, 21)
        if sel:
            fig, ax = plt.subplots(figsize=(11, 4.5))
            for sec in sel:
                sub = idx[idx["sector"] == sec].dropna(subset=["extended"])
                ax.plot(sub["date"], sub["extended"].rolling(roll).mean(),
                        label=f"{sec} (extended)", linewidth=1.2)
            base = idx.dropna(subset=["baseline"]).groupby("date")["baseline"].mean()
            ext = idx.dropna(subset=["extended"]).groupby("date")["extended"].mean()
            ax.plot(base.index, base.rolling(roll).mean(), color=C["muted"],
                    linewidth=1.1, linestyle="--", label="All sectors (baseline)")
            ax.plot(ext.index, ext.rolling(roll).mean(), color=C["maroon"],
                    linewidth=1.6, label="All sectors (extended)")
            _style_ax(ax)
            ax.set_ylabel("Sentiment index")
            ax.set_title("Sector sentiment index, baseline vs extended lexicon")
            ax.legend(fontsize=7.5, ncol=2)
            st.pyplot(fig)
        st.markdown(
            "<span class='small-note'>The extended lexicon lifts the "
            "index off zero and deepens stress-period dips (see report "
            "for the quantified evidence).</span>",
            unsafe_allow_html=True,
        )

    with tab_lexicon:
        ev = load_csv_or_none(TABLES / "lexicon_evidence.csv")
        if ev is None:
            st.info("Lexicon evidence table not found - run "
                    "scripts/make_figures.py first.")
        else:
            d = dict(zip(ev["metric"], ev["value"], strict=False))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Neutral share (baseline)", f"{d['neutral_share_baseline']:.1%}")
            c2.metric("Neutral share (extended)", f"{d['neutral_share_extended']:.1%}")
            c3.metric("Moved off neutral", f"{d['moved_off_neutral']:.1%}")
            c4.metric("Sign flips", f"{d['sign_flips']:.1%}")
            st.markdown(
                f"<span class='small-note'>Pearson correlation between "
                f"baseline and extended scores: "
                f"{d['pearson_correlation']:.3f} - the extension keeps "
                f"the overall shape but re-classifies finance language "
                f"VADER left neutral.</span>",
                unsafe_allow_html=True,
            )

    with tab_quintile:
        qs = load_quintiles()
        ls = load_long_short()

        st.markdown(
            "Rank each day's tickers by extended sentiment into 5 "
            "quintiles and measure forward 1d/3d/5d returns "
            "(no look-ahead: membership uses the 1-day lagged score)."
        )
        q1 = qs[qs["quintile"] == 1]
        daily = q1.groupby("date")["fwd_3d"].mean()
        roll21 = daily.rolling(21).mean()

        fig, ax = plt.subplots(figsize=(12, 4.6))
        ax.scatter(q1["date"], q1["fwd_3d"] * 100, s=4, alpha=0.15,
                   color=C["muted"], label="Q1 ticker-day fwd 3d return")
        ax.plot(roll21.index, roll21 * 100, color=C["blue"], linewidth=1.6,
                label="21-day rolling mean of daily Q1 mean")
        ax.axhline(0, color=C["charcoal"], linewidth=0.8)
        events = [("2020-02-19", "COVID sell-off"), ("2022-09-21", "Rate hikes"),
                  ("2023-03-10", "SVB")]
        for dt, lab in events:
            ax.axvline(pd.Timestamp(dt), color=C["maroon"], linestyle="--",
                       linewidth=1.0)
            ax.annotate(lab, (pd.Timestamp(dt), ax.get_ylim()[1]),
                        xytext=(4, -4), textcoords="offset points",
                        fontsize=7, rotation=90, va="top", color=C["maroon"])
        _style_ax(ax)
        ax.set_ylabel("Forward 3-day return (%)")
        ax.set_title("Worst-sentiment (Q1) stock-day forward returns over time")
        ax.legend(fontsize=8)
        st.pyplot(fig)

        c_l, c_r = st.columns(2)
        with c_l:
            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            ax.plot(ls["date"], ls["long_q5_short_q1"], color=C["teal"],
                    linewidth=1.5)
            ax.axhline(1.0, color=C["charcoal"], linewidth=0.8)
            _style_ax(ax)
            ax.set_ylabel("Growth of $1")
            ax.set_title("Long Q5 / short Q1 cumulative spread")
            st.pyplot(fig)
        with c_r:
            per = load_csv_or_none(TABLES / "quintile_period_summary.csv")
            if per is not None:
                per = per.set_index("period")
                fig, ax = plt.subplots(figsize=(6.5, 3.8))
                ax.bar(per.index, per["mean_fwd_3d"] * 100,
                       color=[C["maroon"] if i < len(per) - 1 else C["blue"]
                              for i in range(len(per))])
                for i, v in enumerate(per["pct_negative_3d"]):
                    ax.text(i, per["mean_fwd_3d"].iloc[i] * 100 + 0.1,
                            f"{v:.0%} neg", ha="center", fontsize=7,
                            color=C["charcoal"])
                _style_ax(ax)
                ax.set_xticks(range(len(per.index)))
                ax.set_xticklabels(per.index, rotation=25, ha="right", fontsize=8)
                ax.set_ylabel("Mean fwd 3d return (%)")
                ax.set_title("Q1 forward returns: stress periods vs the rest")
                st.pyplot(fig)


def page_allocation():
    fr = load_fund_returns()
    st.subheader("Allocation tool")
    st.markdown(
        "Build a portfolio from the 12 funds and inspect the combined "
        "out-of-sample track record. Weights are normalised to sum to 1."
    )
    n = len(fr.columns)
    cols = st.columns(4)
    weights = {}
    for i, fund in enumerate(fr.columns):
        with cols[i % 4]:
            weights[fund] = st.slider(fund.replace(" ", "\n"), 0.0, 1.0,
                                      1.0 / n, 0.01)
    total = sum(weights.values())
    if total <= 1e-9:
        st.warning("Allocate at least some capital.")
        return

    fee_bps = st.slider("Management fee (bps p.a.)", 0, 250, 25, 5)
    fee_daily = (1.0 + fee_bps / 10000.0) ** (1.0 / 252) - 1.0

    port = pd.DataFrame({
        "date": fr.index,
        "return": sum(w * fr[fund] for fund, w in weights.items()) / total
        - fee_daily,
    }).set_index("date")
    g = (1.0 + port["return"]).cumprod()
    dd = g / g.cummax() - 1.0
    ann_ret = port["return"].mean() * 252
    ann_vol = port["return"].std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else float("nan")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Allocated", f"{total:.0%} of capital")
    c2.metric("Annualised return (net)", f"{ann_ret:.2%}")
    c3.metric("Annualised vol", f"{ann_vol:.2%}")
    c4.metric("Sharpe", f"{sharpe:.2f}")

    col_l, col_r = st.columns(2)
    with col_l:
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        ax.plot(g.index, g, color=C["blue"], linewidth=1.5)
        _style_ax(ax)
        ax.set_ylabel("Growth of $1")
        ax.set_title("Combined portfolio - growth of $1")
        st.pyplot(fig)
    with col_r:
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        ax.fill_between(dd.index, dd, 0, color=C["maroon"], alpha=0.55)
        _style_ax(ax)
        ax.set_ylabel("Drawdown")
        ax.set_title("Combined portfolio - drawdown")
        st.pyplot(fig)

    alloc = pd.DataFrame({
        "Fund": list(weights),
        "Weight": [w / total for w in weights.values()],
    }).sort_values("Weight", ascending=False)
    st.dataframe(alloc.style.format({"Weight": "{:.2%}"}), width="stretch")


PAGES = {
    "Dashboard": page_dashboard,
    "Fund Detail": page_fund_detail,
    "Sentiment Analytics": page_sentiment,
    "Allocation Tool": page_allocation,
}
PAGES[page]()
