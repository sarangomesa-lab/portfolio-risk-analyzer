"""
app.py - the screens of the Portfolio Risk Explorer.

WHAT THIS FILE DOES (in plain words)
It builds the web page a client sees: the inputs on the left, the four steps
in the middle, the charts and the explanations. It fetches live prices from
Yahoo Finance, hands them to risk_engine.py for the math, then shows the
results in plain English.

HOW TO READ IT
Lines starting with # are notes for people. Python skips them.
"st." means "Streamlit", the tool that turns Python into a web page.
"""

# ---------- Tools we use ----------
import altair as alt    # draws the charts (it comes with Streamlit)
import pandas as pd     # tables of data
import streamlit as st  # turns this Python file into a web page
import yfinance as yf   # downloads stock prices from Yahoo Finance

# Bring in the calculator functions from our other file.
from risk_engine import (
    EXAMPLE_MIXES,
    KNOWN_TYPES,
    QUESTIONS,
    STOCK_RANGE,
    build_suggestions,
    classify,
    compute_metrics,
    mix_by_type,
    normalize_weights,
    risk_profile,
    simulate_paths,
)

# ---------- Page setup ----------
# Title in the browser tab, and use the full width of the screen.
st.set_page_config(page_title="Portfolio Risk Explorer", layout="wide")

# Colors used in the charts, kept in one place so they stay consistent.
BLUE = "#257de0"        # main color for the portfolio
BLUE_LIGHT = "#cce3fd"  # soft blue for the range of possible outcomes
ORANGE = "#f47230"      # second color, used for "share of risk"
GRAY = "#8a8a8a"        # neutral lines, like the starting amount

# Custom styling (CSS) for the cards and headings. This only changes the look.
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      .hero {background: linear-gradient(135deg, #0e3d7e 0%, #1b64be 100%);
             color: #ffffff; padding: 28px 32px; border-radius: 16px; margin-bottom: 18px;}
      .hero h1 {color: #ffffff; margin: 0 0 6px 0; font-size: 2.1rem;}
      .hero p {color: #dbe8fb; margin: 0; font-size: 1.02rem;}
      .card {background: #ffffff; border: 1px solid #e3e8f0; border-radius: 14px;
             padding: 16px 18px; height: 100%; box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);}
      .card .label {color: #5b6474; font-size: 0.85rem; font-weight: 600; margin-bottom: 4px;}
      .card .value {color: #191919; font-size: 1.75rem; font-weight: 700; line-height: 1.2;}
      .card .means {color: #3d4552; font-size: 0.88rem; margin-top: 8px; line-height: 1.4;}
      .card .term {color: #0e3d7e; font-size: 1.05rem; font-weight: 700;}
      .chip {display: inline-block; font-size: 0.75rem; font-weight: 700; padding: 2px 10px;
             border-radius: 999px; margin-bottom: 8px;}
      .chip.consider {background: #fff1e0; color: #8a4b00;}
      .chip.good {background: #e3f5e6; color: #0b6b1d;}
      .chip.info {background: #e6effc; color: #0e3d7e;}
      .callout {background: #f4f6fa; border-left: 4px solid #1b64be; border-radius: 8px;
                padding: 14px 16px; margin: 10px 0 18px 0; color: #191919;}
      .step-intro {color: #3d4552; font-size: 1.0rem; margin-bottom: 14px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Small helper functions ----------
def pct(x: float) -> str:
    """Show a fraction as a percent: 0.163 -> '16.3%'."""
    return f"{x * 100:,.1f}%"


def usd(x: float) -> str:
    """Show a number as dollars: 1410.2 -> '$1,410'."""
    return f"${x:,.0f}"


def card(label: str, value: str, means: str) -> str:
    """Build one result card: a title, the number, and what it means."""
    return (f'<div class="card"><div class="label">{label}</div>'
            f'<div class="value">{value}</div><div class="means">{means}</div></div>')


def show_cards(items: list) -> None:
    """Put several cards side by side in one row."""
    cols = st.columns(len(items))
    for col, (label, value, means) in zip(cols, items):
        col.markdown(card(label, value, means), unsafe_allow_html=True)


@st.cache_data(ttl=86400, show_spinner=False)
def quote_type(ticker: str):
    """Ask Yahoo whether an unfamiliar ticker is a fund ("ETF") or a company ("EQUITY").
    Saved for a day. If Yahoo doesn't answer, return None and we treat it as a company."""
    try:
        return yf.Ticker(ticker).get_info().get("quoteType")
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner="Getting today's market prices...")
def load_prices(tickers: tuple, years: int) -> pd.DataFrame:
    """Download daily closing prices from Yahoo Finance.

    'auto_adjust' corrects prices for dividends and stock splits, so returns are fair.
    '@st.cache_data(ttl=3600)' saves the result for one hour, so the page is fast
    and we don't ask Yahoo for the same data again and again.
    """
    raw = yf.download(list(tickers), period=f"{years}y", auto_adjust=True, progress=False)
    prices = raw["Close"]                       # keep only the closing price
    if isinstance(prices, pd.Series):           # with one ticker, make it a table too
        prices = prices.to_frame(tickers[0])
    # Drop a ticker with no prices at all (a misspelled symbol), and days when every price is missing.
    # Days where only some holdings are missing are handled later in risk_engine.py.
    return prices.dropna(axis=1, how="all").dropna(how="all")


# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
      <h1>Portfolio Risk Explorer</h1>
      <p>Know your risk style, build a portfolio, see how it really behaved, and explore what
      could happen next. Built for SBDC clients. Educational use only, not investment advice.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Sidebar: the client's inputs ----------
PLAN = "Plan a portfolio (percent)"
OWN = "Check what I own (shares)"

with st.sidebar:
    # The client picks how to describe their holdings.
    mode = st.radio("How do you want to start?", [PLAN, OWN],
                    help="Plan: decide how to split a sum of money. "
                         "Own: enter the shares you already hold to see where you stand today.")

    st.header("Your money")
    if mode == PLAN:
        # How many dollars the client plans to invest.
        amount = st.number_input("Amount to invest ($)", min_value=1_000,
                                 max_value=10_000_000, value=100_000, step=5_000)
    else:
        # In "shares" mode the dollar amount comes from today's prices, so no box is needed.
        st.caption("Your total is worked out from today's prices.")

    # How many years of past prices to study.
    lookback = st.selectbox("Years of history to study", [1, 3, 5, 10], index=2,
                            format_func=lambda y: f"{y} year" + ("s" if y > 1 else ""),
                            help="More years include more good and bad markets, which gives a fairer picture.")

    st.header("Your holdings")
    if mode == PLAN:
        st.caption("Type a ticker symbol and the percent of your money in it. "
                   "The percents must add up to 100. Examples: SPY (a fund of 500 large US "
                   "companies), BND (a US bond fund), GLD (gold).")
        # An editable table with a starting example. Clients can add or remove rows.
        default_holdings = pd.DataFrame({
            "Ticker": ["AAPL", "MSFT", "JPM", "GLD"],
            "Percent": [30.0, 25.0, 25.0, 20.0],
        })
        amount_col = "Percent"
    else:
        st.caption("Type each ticker and how many shares you own. Partial shares are fine, "
                   "for example 1.5 or 0.2.")
        default_holdings = pd.DataFrame({
            "Ticker": ["VOO", "AAPL"],
            "Shares": [1.5, 0.2],
        })
        amount_col = "Shares"
    # key=mode keeps a separate table for each mode, so switching doesn't mix them up.
    holdings = st.data_editor(default_holdings, num_rows="dynamic", hide_index=True,
                              width="stretch", key=f"table_{mode}",
                              column_config={amount_col: st.column_config.NumberColumn(min_value=0.0,
                                                                                       format="%.4g")})

# ---------- Check the inputs before doing any math ----------
holdings = holdings.dropna()                                           # skip empty rows
holdings["Ticker"] = holdings["Ticker"].astype(str).str.strip().str.upper()  # "aapl " -> "AAPL"
holdings = holdings[(holdings["Ticker"] != "") & (holdings[amount_col] > 0)]
# If the same ticker is typed twice, add the rows together.
holdings = holdings.groupby("Ticker", as_index=False, sort=False)[amount_col].sum()

if holdings.empty:
    st.info("Add at least one holding on the left to begin.")
    st.stop()  # stop here until there is something to analyze

if mode == PLAN:
    total_pct = holdings["Percent"].sum()
    if abs(total_pct - 100) > 0.01:
        st.warning(f"Your percents add up to {total_pct:.1f}%. Adjust them to total 100% to see your results.")
        st.stop()

tickers = tuple(holdings["Ticker"])

# ---------- Get live prices ----------
try:
    prices = load_prices(tickers, lookback)
except Exception as err:  # internet or Yahoo problem
    st.error(f"Could not load market data right now. Please try again in a few minutes. ({err})")
    st.stop()

missing = [t for t in tickers if t not in prices.columns]
if missing:
    st.error(f"No prices found for: {', '.join(missing)}. Check the spelling of these tickers.")
    st.stop()

# ---------- Turn the inputs into weights (each holding's share of the money) ----------
if mode == PLAN:
    # Turn 30, 25, 25, 20 into 0.30, 0.25, 0.25, 0.20.
    weights = normalize_weights(dict(zip(holdings["Ticker"], holdings["Percent"])))
else:
    # Latest price for each ticker: the last day that has a price.
    latest = pd.Series({t: prices[t].dropna().iloc[-1] for t in tickers})
    shares = pd.Series(dict(zip(holdings["Ticker"], holdings["Shares"])))
    # Value of each holding today = shares x today's price.
    values = shares * latest
    amount = float(values.sum())  # the client's total portfolio value today
    # Each holding's share of the total, used for the rest of the analysis.
    weights = normalize_weights(values.to_dict())

    st.subheader("Where you stand today")
    show_cards([
        ("Total value today", usd(amount), f"Based on the latest prices for your {len(tickers)} holdings."),
        ("Largest holding", f"{weights.idxmax()} · {pct(weights.max())}",
         "This one holding drives much of your results, good or bad."
         if weights.max() > 0.35 else "No single holding dominates your portfolio."),
        ("Number of holdings", f"{len(tickers)}",
         "Funds like VOO already hold hundreds of companies, so one fund can be well spread out."),
    ])
    st.write("")
    current = pd.DataFrame({
        "Ticker": tickers,
        "Shares": shares.values,
        "Latest price": latest.values,
        "Value today": values.values,
        "Share of portfolio": weights.reindex(tickers).values * 100,
    })
    st.dataframe(current, hide_index=True, width="stretch", column_config={
        "Shares": st.column_config.NumberColumn(format="%.4g"),
        "Latest price": st.column_config.NumberColumn(format="$%.2f"),
        "Value today": st.column_config.NumberColumn(format="$%.2f"),
        "Share of portfolio": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
    })
    st.caption("The steps below test your current mix: they show how these same percentages "
               "would have behaved over the past years, and what could happen next.")

# ---------- Do the math (see risk_engine.py) ----------
m = compute_metrics(prices, weights, amount)
last_date = prices.index[-1].date()
st.caption(f"Live market data through {last_date:%B %d, %Y}, from Yahoo Finance. "
           f"Updates about once an hour. Based on {m['years']:.1f} years of daily prices.")

# The four steps, shown as tabs.
step1, step2, step3, step4, step5 = st.tabs([
    "Step 1 · Your risk style",
    "Step 2 · Your portfolio",
    "Step 3 · What could happen",
    "Step 4 · Learn the terms",
    "Step 5 · Ideas to consider",
])

# ==========================================================================
# STEP 1: Risk style quiz
# ==========================================================================
with step1:
    st.subheader("How much risk fits you?")
    st.markdown('<div class="step-intro">Before choosing investments, know how much ups and downs '
                'you can live with. Answer three questions.</div>', unsafe_allow_html=True)

    answers = {}
    for key, q in QUESTIONS.items():
        # A multiple-choice question; we record the points for the chosen answer.
        choice = st.radio(q["text"], list(q["options"].keys()), key=f"q_{key}", horizontal=True)
        answers[key] = q["options"][choice]

    label, score, (lo, hi) = risk_profile(answers)
    vol = m["ann_vol"]

    # Compare the portfolio's real yearly swing with the range for this risk style.
    if vol < lo:
        verdict = ("Your portfolio is <b>calmer</b> than the usual range for your style. "
                   "You may have room for a bit more growth.")
    elif vol > hi:
        verdict = ("Your portfolio <b>swings more</b> than the usual range for your style. "
                   "Consider steadier holdings, such as a bond fund, or less in the most jumpy ones.")
    else:
        verdict = "Your portfolio's swings <b>fit</b> the usual range for your style."

    show_cards([
        ("Your risk style", label, f"Score {score} out of 9."),
        ("Usual yearly swing for this style", f"{pct(lo)} to {pct(hi)}",
         "A rough teaching range, not a rule."),
        ("Your portfolio's yearly swing", pct(vol), verdict),
    ])
    st.caption("These ranges are teaching guidelines for this tool, not investment advice. "
               "A licensed advisor should review a client's full situation.")

# ==========================================================================
# STEP 2: What the portfolio did in the past
# ==========================================================================
with step2:
    st.subheader("How your portfolio really behaved")
    st.markdown(f'<div class="step-intro">This is what your exact mix would have done over the last '
                f'{m["years"]:.1f} years, using real prices.</div>', unsafe_allow_html=True)

    show_cards([
        ("Average yearly return", pct(m["cagr"]),
         f"If you had invested {usd(amount)}, it grew about {pct(m['cagr'])} a year on average."),
        ("Value today", usd(m["growth"].iloc[-1]),
         f"Your {usd(amount)} would be worth this now, a total change of {pct(m['total_return'])}."),
        ("Typical yearly swing", pct(m["ann_vol"]),
         f"In a normal year, your balance could land about {usd(m['ann_vol'] * amount)} above or below its average."),
        ("Worst drop from a high", pct(m["max_drawdown"]),
         f"At its worst, ending {m['max_drawdown_date']:%b %d, %Y}, the value fell this far from its peak, "
         f"about {usd(-m['max_drawdown'] * amount)} on paper."),
    ])

    # --- Chart: growth of the investment over time ---
    st.markdown("#### Growth of your investment")
    growth_df = m["growth"].rename("Value").reset_index()
    growth_df.columns = ["Date", "Value"]
    growth_chart = (
        alt.Chart(growth_df)
        .mark_area(line={"color": BLUE, "strokeWidth": 2}, color=BLUE, opacity=0.12)
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Value:Q", title="Portfolio value ($)", axis=alt.Axis(format="$,.0f")),
            tooltip=[alt.Tooltip("Date:T", format="%b %d, %Y"),
                     alt.Tooltip("Value:Q", format="$,.0f")],
        )
        .properties(height=280)
    )
    st.altair_chart(growth_chart, width="stretch")

    # --- Chart: drawdown (how far below the last high) ---
    st.markdown("#### How far below its last high, day by day")
    st.caption("Zero means the portfolio was at a new high. Dips show losing stretches and how long "
               "they took to recover.")
    dd_df = m["drawdown"].rename("Drawdown").reset_index()
    dd_df.columns = ["Date", "Drawdown"]
    dd_chart = (
        alt.Chart(dd_df)
        .mark_area(line={"color": BLUE, "strokeWidth": 2}, color=BLUE, opacity=0.12)
        .encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Drawdown:Q", title="Below last high", axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("Date:T", format="%b %d, %Y"),
                     alt.Tooltip("Drawdown:Q", format=".1%")],
        )
        .properties(height=200)
    )
    st.altair_chart(dd_chart, width="stretch")

    # --- Bad days ---
    st.markdown("#### What a bad day could cost")
    show_cards([
        ("Bad day (about 1 in 20)", usd(m["var95_dollars"]),
         f"On 19 out of 20 days, your loss was smaller than this ({pct(m['var95_pct'])} of your money). "
         "Experts call this Value at Risk."),
        ("Average loss on those worst days", usd(m["cvar95_dollars"]),
         f"When one of those bad days happened, the average loss was this much ({pct(m['cvar95_pct'])}). "
         "Experts call this Expected Shortfall."),
    ])

    # --- Chart: share of money vs share of risk ---
    st.markdown("#### Where your money is vs. where your risk comes from")
    st.caption("A holding can take a bigger share of the risk than of the money if its price jumps a lot.")
    split = pd.DataFrame({
        "Ticker": list(weights.index) * 2,
        "Measure": ["Share of money"] * len(weights) + ["Share of risk"] * len(weights),
        "Share": list(weights.values) + list(m["risk_contribution"].values),
    })
    split_chart = (
        alt.Chart(split)
        .mark_bar(cornerRadiusEnd=4, height=14)
        .encode(
            y=alt.Y("Ticker:N", title=None, sort=list(weights.index)),
            yOffset=alt.YOffset("Measure:N"),
            x=alt.X("Share:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("Measure:N", scale=alt.Scale(range=[BLUE, ORANGE]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Ticker", "Measure", alt.Tooltip("Share:Q", format=".1%")],
        )
        .properties(height=max(160, 60 * len(weights)))
    )
    st.altair_chart(split_chart, width="stretch")
    top = m["risk_contribution"].idxmax()
    st.markdown(f'<div class="callout"><b>{top}</b> holds {pct(weights[top])} of your money but causes '
                f'{pct(m["risk_contribution"][top])} of your portfolio\'s ups and downs.</div>',
                unsafe_allow_html=True)

    # --- Chart: correlation heatmap ---
    if len(weights) > 1:
        st.markdown("#### Do your holdings move together?")
        st.caption("1.00 means two holdings move in lockstep. Near 0 means they move independently, "
                   "which cushions losses. Below 0 means they tend to move in opposite directions.")
        # Reshape the grid into one row per pair, which is what the chart needs.
        corr = m["correlation"].copy()
        corr.index.name = "Ticker"
        corr.columns.name = None
        corr = corr.reset_index().melt(id_vars="Ticker", var_name="With", value_name="Corr")
        base = alt.Chart(corr).encode(
            x=alt.X("With:N", title=None, sort=list(weights.index)),
            y=alt.Y("Ticker:N", title=None, sort=list(weights.index)),
        )
        heat = base.mark_rect(stroke="#ffffff", strokeWidth=2).encode(
            color=alt.Color("Corr:Q", scale=alt.Scale(domain=[-1, 0, 1],
                                                      range=["#ec4647", "#efefef", "#1b64be"]),
                            legend=None),
            tooltip=["Ticker", "With", alt.Tooltip("Corr:Q", format=".2f")],
        )
        labels = base.mark_text(fontSize=13).encode(
            text=alt.Text("Corr:Q", format=".2f"),
            color=alt.condition("datum.Corr > 0.6", alt.value("#ffffff"), alt.value("#191919")),
        )
        st.altair_chart((heat + labels).properties(height=60 * len(weights) + 20),
                        width="stretch")

    with st.expander("How are these numbers calculated?"):
        st.markdown(
            "- **Daily return:** today's price divided by yesterday's, minus 1, for each holding.\n"
            "- **Portfolio return:** each holding's return times its share of your money, added up.\n"
            "- **Average yearly return:** the steady yearly rate that turns your starting amount into the ending value.\n"
            "- **Yearly swing (volatility):** how spread out the daily returns are, scaled to a year.\n"
            "- **Worst drop:** the largest fall from a previous high.\n"
            "- **Bad day:** the daily loss that only 1 day in 20 was worse than.\n\n"
            "The full code, with a note on every step, is on GitHub."
        )

# ==========================================================================
# STEP 3: Possible futures
# ==========================================================================
with step3:
    st.subheader("What could happen next")
    st.markdown('<div class="step-intro">Nobody can predict markets. Instead, we build 2,000 possible '
                'futures using your portfolio\'s real ups and downs, and show the range.</div>',
                unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    # How many years ahead to look.
    horizon = c1.select_slider("How many years ahead?", options=[1, 3, 5, 10, 20], value=5)
    # The average yearly return to assume. We start cautious on purpose.
    exp_ret = c2.slider("Expected average yearly return (%)", min_value=0.0, max_value=12.0,
                        value=6.0, step=0.5,
                        help="We start at a cautious 6%. Past returns, especially from a few strong "
                             "years, should not be assumed to repeat.") / 100

    sim = simulate_paths(m["daily_returns"], amount, horizon, exp_ret)
    bands = sim["bands"]
    final = bands.iloc[-1]

    show_cards([
        ("Bad case (1 in 20 futures did worse)", usd(final["low"]),
         f"A tough but realistic outcome after {horizon} years."),
        ("Middle case", usd(final["mid"]), "Half of the futures ended above this, half below."),
        ("Good case (1 in 20 did better)", usd(final["high"]), "A strong but realistic outcome."),
        ("Chance of ending below what you put in", pct(sim["prob_loss"]),
         f"Chance of losing 20% or more: {pct(sim['prob_big_loss'])}."),
    ])

    # --- Chart: shaded range of outcomes with the middle line ---
    band_df = bands.rename_axis("Years").reset_index()
    band_df["Start"] = amount
    area = alt.Chart(band_df).mark_area(color=BLUE_LIGHT, opacity=0.8).encode(
        x=alt.X("Years:Q", title="Years from today"),
        y=alt.Y("low:Q", title="Portfolio value ($)", axis=alt.Axis(format="$,.0f")),
        y2="high:Q",
        tooltip=[alt.Tooltip("Years:Q", format=".1f"),
                 alt.Tooltip("low:Q", title="Bad case", format="$,.0f"),
                 alt.Tooltip("mid:Q", title="Middle case", format="$,.0f"),
                 alt.Tooltip("high:Q", title="Good case", format="$,.0f")],
    )
    mid = alt.Chart(band_df).mark_line(color=BLUE, strokeWidth=2).encode(x="Years:Q", y="mid:Q")
    start = alt.Chart(band_df).mark_line(color=GRAY, strokeDash=[4, 4], strokeWidth=1.5).encode(
        x="Years:Q", y="Start:Q")
    st.altair_chart((area + mid + start).properties(height=320), width="stretch")
    st.caption("Shaded area: the range from the bad case to the good case. Blue line: the middle case. "
               "Dashed line: the amount you started with.")

    st.markdown(
        f'<div class="callout">In plain words: after {horizon} years, most futures put your {usd(amount)} '
        f'between <b>{usd(final["low"])}</b> and <b>{usd(final["high"])}</b>. There is about a '
        f'<b>{pct(sim["prob_loss"])}</b> chance it ends below what you invested.</div>',
        unsafe_allow_html=True,
    )
    st.caption("These are simulations, not guarantees. They leave out fees, taxes and inflation, and "
               "they can be wrong if markets behave differently than in the past.")

# ==========================================================================
# STEP 4: Glossary, filled in with the client's own numbers
# ==========================================================================
with step4:
    st.subheader("Plain-English guide to the numbers")
    terms = [
        ("Return", f"How much your money grew or shrank. Yours averaged {pct(m['cagr'])} a year."),
        ("Volatility (yearly swing)",
         f"How much your balance tends to move up and down in a year. Yours is {pct(m['ann_vol'])}."),
        ("Maximum drawdown (worst drop)",
         f"The biggest fall from a high point. Yours was {pct(m['max_drawdown'])}. It shows how a bad stretch "
         "felt, not what the next one will be."),
        ("Value at Risk (bad day)",
         f"On 19 of 20 days, losses were smaller than this. Yours: {usd(m['var95_dollars'])}."),
        ("Expected Shortfall (average bad day)",
         f"The average loss on the worst 1 in 20 days. Yours: {usd(m['cvar95_dollars'])}."),
        ("Correlation",
         "How closely two holdings move together, from -1 (opposite) to +1 (same). Lower numbers spread risk."),
        ("Diversification",
         "Owning things that don't all fall at the same time, so one loss doesn't sink everything."),
        ("Risk contribution",
         "How much of your portfolio's ups and downs come from each holding."),
        ("Simulation",
         "Building many possible futures from past ups and downs, to see a range instead of one guess."),
    ]
    for i in range(0, len(terms), 3):  # three cards per row
        cols = st.columns(3)
        for col, (term, meaning) in zip(cols, terms[i:i + 3]):
            col.markdown(f'<div class="card"><div class="term">{term}</div>'
                         f'<div class="means">{meaning}</div></div>', unsafe_allow_html=True)
        st.write("")

# ==========================================================================
# STEP 5: Ideas to consider, based on the portfolio and the risk style
# ==========================================================================
with step5:
    st.subheader("Ideas to consider")
    st.markdown('<div class="step-intro">We ran a few simple checks on your portfolio, using your risk style '
                f'from Step 1 (<b>{label}</b>). These are learning points to talk over with an advisor, not '
                'instructions to buy or sell.</div>', unsafe_allow_html=True)

    # What kind of investment is each holding? Known tickers come from a list in risk_engine.py;
    # unfamiliar ones are looked up on Yahoo.
    types = {t: classify(t, None if t in KNOWN_TYPES else quote_type(t)) for t in weights.index}
    ideas = build_suggestions(weights, types, label, (lo, hi), m)

    n_consider = sum(i["status"] == "consider" for i in ideas)
    if n_consider:
        st.markdown(f'<div class="callout">We found <b>{n_consider}</b> thing{"s" if n_consider > 1 else ""} '
                    'worth a closer look. They are listed first.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="callout">Nothing major stood out. Read the tips below to keep it that way.'
                    '</div>', unsafe_allow_html=True)

    # Each idea is a card with a colored label (the label text says the same thing as the color).
    chip_text = {"consider": "Worth a look", "good": "Looks good", "info": "Good to know"}
    for i in range(0, len(ideas), 2):  # two cards per row
        cols = st.columns(2)
        for col, idea in zip(cols, ideas[i:i + 2]):
            col.markdown(
                f'<div class="card"><span class="chip {idea["status"]}">{chip_text[idea["status"]]}</span>'
                f'<div class="term">{idea["title"]}</div><div class="means">{idea["text"]}</div></div>',
                unsafe_allow_html=True)
        st.write("")

    # --- Your mix by type of investment ---
    st.markdown("#### What your money is in")
    mix = mix_by_type(weights, types)
    show_cards([
        ("Stocks", pct(mix["Stocks"]), "Grow the most over time, but swing the most."),
        ("Bonds & cash", pct(mix["Bonds & cash"]), "Usually steadier. Pay interest."),
        ("Other (gold, real estate)", pct(mix["Other (gold, real estate)"]),
         "Can move differently from stocks and bonds."),
    ])
    st.write("")
    type_table = pd.DataFrame({"Ticker": list(weights.index),
                               "What it is": [types[t] for t in weights.index],
                               "Share of portfolio": weights.values * 100})
    st.dataframe(type_table, hide_index=True, width="stretch", column_config={
        "Share of portfolio": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)})
    st.caption("A ticker the tool doesn't recognize is counted as an individual company (or as a stock fund "
               "if Yahoo lists it as a fund).")

    # --- An example mix for this risk style, compared with the client's portfolio ---
    st.markdown(f"#### An example mix for a {label.lower()} investor")
    ex = EXAMPLE_MIXES[label]
    slo, shi = STOCK_RANGE[label]
    st.markdown(
        f"Many example portfolios for a {label.lower()} investor hold about **{slo:.0%} to {shi:.0%} in stocks** "
        "and the rest in bonds. Here is a simple version built from three broad, low-cost funds: "
        f"**VTI** (all US stocks) {ex['VTI']:.0f}%, **VXUS** (stocks outside the US) {ex['VXUS']:.0f}%, "
        f"and **BND** (US bonds) {ex['BND']:.0f}%. It is an example for learning, not a recommendation."
    )
    try:
        ex_prices = load_prices(tuple(ex.keys()), lookback)
        ex_m = compute_metrics(ex_prices, normalize_weights(ex), amount)
        compare = pd.DataFrame({
            "Measure": ["Average yearly return", "Typical yearly swing", "Worst drop from a high",
                        "Bad day (1 in 20)"],
            "Your portfolio": [pct(m["cagr"]), pct(m["ann_vol"]), pct(m["max_drawdown"]), usd(m["var95_dollars"])],
            f"Example {label.lower()} mix": [pct(ex_m["cagr"]), pct(ex_m["ann_vol"]), pct(ex_m["max_drawdown"]),
                                             usd(ex_m["var95_dollars"])],
        })
        st.dataframe(compare, hide_index=True, width="stretch")
        st.caption(f"Both use the same {m['years']:.0f} years of real prices and the same {usd(amount)}. "
                   "To explore the example yourself, switch to 'Plan a portfolio' and type it in.")
    except Exception:
        st.caption("The comparison with the example mix is not available right now.")

    # --- Where these ideas come from ---
    with st.expander("Where do these ideas come from?"):
        st.markdown(
            "- U.S. Securities and Exchange Commission, [Beginners' Guide to Asset Allocation, Diversification, "
            "and Rebalancing](https://www.investor.gov/introduction-investing/investing-basics/glossary/"
            "beginners-guide-asset-allocation-diversification-and-rebalancing)\n"
            "- FINRA, [Concentrate on Concentration Risk](https://www.finra.org/investors/insights/"
            "concentration-risk)\n"
            "- Vanguard, [LifeStrategy Funds](https://investor.vanguard.com/mutual-funds/lifestrategy) "
            "(example mixes of 20%, 40%, 60% and 80% stocks)\n\n"
            "The exact limits this tool uses, such as 20% in one company, are teaching settings chosen for "
            "this tool. They are listed and explained in risk_engine.py."
        )
    st.caption("Educational use only, not investment advice. The right mix depends on your full situation, "
               "including your business, your debts and when you need the money. Consider talking with a "
               "licensed financial professional before making changes.")
