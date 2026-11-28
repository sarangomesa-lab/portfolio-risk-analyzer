import pandas as pd
import streamlit as st
import yfinance as yf

from risk_engine import (
    QUESTIONS,
    compute_metrics,
    normalize_weights,
    risk_profile,
    simulate_paths,
)

st.set_page_config(page_title="Portfolio Risk Explorer", layout="wide")


@st.cache_data(ttl=3600, show_spinner="Fetching current market data...")
def load_prices(tickers: tuple, years: int) -> pd.DataFrame:
    """Adjusted closing prices from Yahoo Finance. Cached for one hour."""
    raw = yf.download(list(tickers), period=f"{years}y", auto_adjust=True, progress=False)
    prices = raw["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    return prices.dropna()


def pct(x: float) -> str:
    return f"{x * 100:,.1f}%"


def usd(x: float) -> str:
    return f"${x:,.0f}"


st.title("Portfolio Risk Explorer")
st.caption(
    "Build a portfolio, see how much it has swung in the past, and understand "
    "what could happen next. Educational use only, not investment advice."
)

# ---------- Inputs ----------
with st.sidebar:
    st.header("1. Your money")
    amount = st.number_input("Amount to invest ($)", min_value=1_000,
                             max_value=10_000_000, value=100_000, step=5_000)
    lookback = st.selectbox("History to analyze", [1, 3, 5], index=1,
                            format_func=lambda y: f"{y} year(s)")

    st.header("2. Your holdings")
    st.write("Enter a ticker and the percentage of your money in it. Percentages must total 100.")
    default_holdings = pd.DataFrame({
        "Ticker": ["AAPL", "MSFT", "JPM", "GLD"],
        "Percent": [30.0, 25.0, 25.0, 20.0],
    })
    holdings = st.data_editor(default_holdings, num_rows="dynamic", hide_index=True,
                              use_container_width=True)

holdings = holdings.dropna()
holdings["Ticker"] = holdings["Ticker"].astype(str).str.strip().str.upper()
holdings = holdings[holdings["Ticker"] != ""]
total_pct = holdings["Percent"].sum()

if holdings.empty:
    st.info("Add at least one holding in the sidebar to begin.")
    st.stop()

if abs(total_pct - 100) > 0.01:
    st.warning(f"Your percentages total {total_pct:.1f}%. They must total 100% before the analysis runs.")
    st.stop()

weights = normalize_weights(dict(zip(holdings["Ticker"], holdings["Percent"])))
tickers = tuple(weights.index)

try:
    prices = load_prices(tickers, lookback)
except Exception as err:  # network or ticker errors
    st.error(f"Could not load market data: {err}")
    st.stop()

missing = [t for t in tickers if t not in prices.columns]
if missing:
    st.error(f"No price data found for: {', '.join(missing)}. Check the spelling of these tickers.")
    st.stop()

metrics = compute_metrics(prices, weights, amount)
last_date = prices.index[-1].date()

st.caption(f"Market data through {last_date}. Refreshes automatically about once an hour.")

tab_portfolio, tab_profile, tab_projection, tab_learn = st.tabs(
    ["My Portfolio", "Risk Profile", "What Could Happen", "Learn the Terms"]
)

# ---------- Tab 1: My Portfolio ----------
with tab_portfolio:
    st.subheader("Your allocation in dollars")
    alloc = pd.DataFrame({
        "Ticker": weights.index,
        "Share of portfolio": [pct(w) for w in weights.values],
        "Dollars invested": [usd(w * amount) for w in weights.values],
        "Share of total risk": [pct(metrics["risk_contribution"][t]) for t in weights.index],
    })
    st.dataframe(alloc, hide_index=True, use_container_width=True)
    st.caption("'Share of total risk' can differ from 'share of portfolio'. A holding that moves a lot "
               "adds more risk per dollar.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average yearly return", pct(metrics["cagr"]))
    c2.metric("Typical yearly swing (volatility)", pct(metrics["ann_vol"]))
    c3.metric("Worst drop from a peak", pct(metrics["max_drawdown"]))
    c4.metric("Value today if you invested at start", usd(metrics["growth"].iloc[-1]))

    st.subheader("Growth of your investment")
    st.line_chart(metrics["growth"].rename("Portfolio value ($)"))

    st.subheader("What a bad day could cost")
    d1, d2 = st.columns(2)
    d1.metric("On a bad day (1 in 20), you could lose about",
              usd(metrics["var95_dollars"]), help="95% one-day Value at Risk, from past data")
    d2.metric("Average loss on those worst days", usd(metrics["cvar95_dollars"]),
              help="Expected Shortfall (CVaR), the average of the worst 5% of days")

    st.subheader("How the holdings move together")
    st.caption("Values near 1 mean two holdings tend to move together. Lower values mean more diversification.")
    st.dataframe(metrics["correlation"].style.format("{:.2f}").background_gradient(cmap="Blues", vmin=-1, vmax=1),
                 use_container_width=True)

# ---------- Tab 2: Risk Profile ----------
with tab_profile:
    st.subheader("How much risk fits you?")
    st.write("Answer three quick questions. This is a teaching tool, not a formal risk assessment.")
    answers = {}
    for key, q in QUESTIONS.items():
        choice = st.radio(q["text"], list(q["options"].keys()), key=f"q_{key}")
        answers[key] = q["options"][choice]

    label, score, (lo, hi) = risk_profile(answers)
    st.success(f"Your risk profile: **{label}** (score {score} of 9)")

    vol = metrics["ann_vol"]
    if vol < lo:
        fit = "Your portfolio is calmer than the typical range for your profile. You may have room to take a bit more growth risk."
    elif vol > hi:
        fit = "Your portfolio swings more than the typical range for your profile. Consider adding steadier holdings or reducing the most volatile ones."
    else:
        fit = "Your portfolio's typical swing fits within the range for your profile."
    st.write(f"Your portfolio's typical yearly swing is **{pct(vol)}**. A rough range for a **{label.lower()}** "
             f"investor is about **{pct(lo)} to {pct(hi)}**.")
    st.write(fit)
    st.caption("These ranges are illustrative teaching guidelines, not investment advice. A licensed advisor "
               "should review a client's full situation.")

# ---------- Tab 3: Projections ----------
with tab_projection:
    st.subheader("What could happen to your money")
    st.write(
        "This simulation resamples the portfolio's past daily returns thousands of times to show a *range* "
        "of possible outcomes. It is more honest than a single predicted number, but it still assumes the "
        "future looks somewhat like the past."
    )
    horizon = st.select_slider("Time horizon", options=[1, 5, 10, 20], value=5,
                               format_func=lambda y: f"{y} year(s)")
    bands = simulate_paths(metrics["daily_returns"], amount, horizon)
    st.line_chart(bands)

    final = bands.iloc[-1]
    st.write(
        f"After {horizon} year(s), in 90 out of 100 simulated futures your {usd(amount)} would end between "
        f"**{usd(final.iloc[0])}** and **{usd(final.iloc[2])}**, with a middle outcome near **{usd(final.iloc[1])}**."
    )
    st.caption("Simulated outcomes are not guarantees. They exclude fees, taxes, and inflation, and they can "
               "be wrong if markets change in ways the past did not show.")

# ---------- Tab 4: Learn ----------
with tab_learn:
    st.subheader("Plain-English guide to the numbers")
    st.markdown(
        f"""
**Average yearly return.** What your money grew by each year on average over the period you chose.
Your portfolio grew **{pct(metrics['total_return'])}** in total.

**Typical yearly swing (volatility).** How much the value tends to move up or down in a year. A swing of
{pct(metrics['ann_vol'])} means that in a typical year, your balance could land about that far above or below
its average.

**Worst drop from a peak (maximum drawdown).** The largest fall from a previous high. This one was
{pct(metrics['max_drawdown'])}, ending on {metrics['max_drawdown_date'].date()}. It tells you what a bad stretch
felt like, not what the next one will be.

**Value at Risk (VaR).** On about 1 in 20 days, the loss is expected to be smaller than this amount. The
95% one-day figure here is {usd(metrics['var95_dollars'])}.

**Expected Shortfall (CVaR).** On the worst 1 in 20 days, the average loss. Here it is
{usd(metrics['cvar95_dollars'])}. It is always at least as large as VaR.

**Correlation.** How closely two holdings move together. Holdings with low correlation can cushion each other
when markets fall.

**Share of total risk.** A holding's share of the portfolio's overall swing. A small position in a very
volatile asset can drive much of the risk.
"""
    )
