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
import html             # makes typed text safe to put in the summary page

import altair as alt    # draws the charts (it comes with Streamlit)
import pandas as pd     # tables of data
import streamlit as st  # turns this Python file into a web page
import streamlit.components.v1 as components  # shows the summary preview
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
    readiness_check,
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
step0, step1, step2, step3, step5, summary_tab, step4 = st.tabs([
    "Step 0 · Ready to invest?",
    "Step 1 · Your risk style",
    "Step 2 · Your portfolio",
    "Step 3 · What could happen",
    "Step 4 · Ideas to consider",
    "Step 5 · Your summary",
    "Glossary",
])

# ==========================================================================
# STEP 0: Am I ready to invest?
# ==========================================================================
with step0:
    st.subheader("Are you ready to invest?")
    st.markdown('<div class="step-intro">Before picking investments, make sure your foundation is solid. '
                'For a business owner, that means cash for life, cash for the business, and no expensive debt. '
                'Answer four quick questions.</div>', unsafe_allow_html=True)

    r1, r2 = st.columns(2)
    # Months of personal living costs the client has saved in cash.
    emergency = r1.number_input("How many months of personal living costs do you have saved?",
                                min_value=0.0, max_value=60.0, value=3.0, step=0.5)
    # Months the business could pay its bills with the cash it has.
    biz_cash = r2.number_input("How many months could your business pay its bills with cash on hand?",
                               min_value=0.0, max_value=60.0, value=3.0, step=0.5)
    r3, r4 = st.columns(2)
    # High-interest debt, such as credit cards.
    debt = r3.radio("Do you carry high-interest debt, such as credit card balances?", ["No", "Yes"],
                    horizontal=True) == "Yes"
    # Money needed in the next two years.
    soon = r4.radio("Will you need this money within 2 years (for the business or anything else)?",
                    ["No", "Yes"], horizontal=True) == "Yes"

    ready_items = readiness_check(emergency, biz_cash, debt, soon)
    n_todo = sum(i["status"] == "consider" for i in ready_items)
    if n_todo == 0:
        ready_verdict = "Your foundation looks solid. You are in a good position to start investing."
    elif n_todo == 1:
        ready_verdict = "Almost there. Take care of the item marked 'Worth a look' first, or alongside investing."
    else:
        ready_verdict = (f"{n_todo} items need attention first. It is usually wise to fix these before "
                         "investing, so a surprise doesn't force you to sell at a bad time.")
    st.markdown(f'<div class="callout"><b>{ready_verdict}</b></div>', unsafe_allow_html=True)

    chip_text = {"consider": "Worth a look", "good": "Looks good", "info": "Good to know"}
    for i in range(0, len(ready_items), 2):  # two cards per row
        cols = st.columns(2)
        for col, item in zip(cols, ready_items[i:i + 2]):
            col.markdown(
                f'<div class="card"><span class="chip {item["status"]}">{chip_text[item["status"]]}</span>'
                f'<div class="term">{item["title"]}</div><div class="means">{item["text"]}</div></div>',
                unsafe_allow_html=True)
        st.write("")

    # --- The business as an investment ---
    st.markdown("#### Your business is your biggest investment")
    st.markdown("For most owners, the business is worth more than everything else they own, and it is "
                "invested in one company, in one place. Investing outside the business spreads that risk.")
    b1, b2 = st.columns(2)
    biz_value = b1.number_input("Rough value of your business ($, optional)", min_value=0,
                                max_value=100_000_000, value=0, step=10_000,
                                help="A rough guess is fine. Leave at 0 to skip.")
    other_savings = b2.number_input("Other savings and investments, not counting this portfolio ($)",
                                    min_value=0, max_value=100_000_000, value=0, step=5_000)
    if biz_value:
        total_wealth = biz_value + other_savings + amount
        biz_share = biz_value / total_wealth
        show_cards([
            ("Business share of everything you own", pct(biz_share),
             f"Out of about {usd(total_wealth)} in total (business, other savings and this portfolio)."),
            ("This portfolio's share", pct(amount / total_wealth),
             "Money that does not depend on how your business does."),
        ])
        st.write("")
        if biz_share > 0.5:
            st.markdown('<div class="callout">More than half of what you own depends on one business. That is '
                        'normal for owners, and it is one more reason to keep this portfolio well spread out '
                        'rather than in a few stocks, especially stocks in your own industry.</div>',
                        unsafe_allow_html=True)

    # --- Retirement accounts for the self-employed ---
    with st.expander("Retirement accounts for business owners"):
        st.markdown(
            "Business owners can open their own retirement accounts, such as a **SEP IRA** or a "
            "**Solo 401(k)**, and these can lower the taxes you pay now. Rules and limits change every year, so "
            "check the [IRS retirement plans page for the self-employed]"
            "(https://www.irs.gov/retirement-plans/retirement-plans-for-self-employed-people) or ask a tax "
            "professional which one fits your business."
        )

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
# STEP 3: Possible futures, with monthly deposits, fees and inflation
# ==========================================================================
with step3:
    st.subheader("What could happen next")
    st.markdown('<div class="step-intro">Nobody can predict markets. Instead, we build 2,000 possible '
                'futures using your portfolio\'s real ups and downs, and show the range. Set your plan below.'
                '</div>', unsafe_allow_html=True)

    # --- The client's plan ---
    c1, c2, c3 = st.columns(3)
    # How many years ahead to look.
    horizon = c1.select_slider("How many years ahead?", options=[1, 3, 5, 10, 15, 20, 30], value=10)
    # How much the client adds every month (0 = just the starting amount).
    monthly = c2.number_input("Monthly deposit ($)", min_value=0, max_value=100_000, value=0, step=50,
                              help="Many people invest a set amount every month. Leave at 0 to see only the "
                                   "starting amount grow.")
    # An optional goal, in today's dollars.
    goal = c3.number_input("Goal in today's dollars ($, optional)", min_value=0, max_value=50_000_000,
                           value=0, step=10_000,
                           help="For example, what you want for retirement or to buy a building. "
                                "Leave at 0 to skip.")

    with st.expander("Assumptions (you can change these)", expanded=False):
        a1, a2, a3 = st.columns(3)
        # The average yearly return to assume. We start cautious on purpose.
        exp_ret = a1.slider("Expected average yearly return (%)", 0.0, 12.0, 6.0, 0.5,
                            help="We start at a cautious 6%. Past returns, especially from a few strong "
                                 "years, should not be assumed to repeat.") / 100
        # Yearly fund fees (the "expense ratio") plus any advisor fee.
        fee = a2.slider("Yearly fees (%)", 0.0, 2.5, 0.2, 0.05,
                        help="Fund fees (the 'expense ratio') plus any advisor fee, as a percent of your "
                             "balance each year. Broad index funds often charge well under 0.2%.") / 100
        # How fast prices rise. Used to show results in today's dollars.
        infl = a3.slider("Inflation (%)", 0.0, 6.0, 3.0, 0.5,
                         help="How fast everyday prices rise. We use it to show what future money "
                              "would buy today.") / 100
    real = st.toggle("Show results in today's dollars (after inflation)", value=True,
                     help="$100,000 in 20 years will buy less than $100,000 today. Today's dollars "
                          "make future amounts easier to compare.")

    sim = simulate_paths(m["daily_returns"], amount, horizon, exp_ret, monthly=monthly,
                         annual_fee=fee, inflation=infl, goal=goal or None)
    bands = sim["bands_real"] if real else sim["bands"]
    final = bands.iloc[-1]
    dollars = "today's dollars" if real else "future dollars"

    cards = [
        ("Bad case (1 in 20 futures did worse)", usd(final["low"]), f"In {dollars}, after {horizon} years."),
        ("Middle case", usd(final["mid"]), "Half of the futures ended above this, half below."),
        ("Good case (1 in 20 did better)", usd(final["high"]), "A strong but realistic outcome."),
        ("Chance of ending below what you put in", pct(sim["prob_loss"]),
         f"You put in {usd(sim['invested'])} in total. Chance of ending 20% or more below that: "
         f"{pct(sim['prob_big_loss'])}."),
    ]
    if goal:
        cards.append(("Chance of reaching your goal", pct(sim["prob_goal"]),
                      f"Share of futures that reach {usd(goal)} in today's dollars."))
    show_cards(cards)

    # --- Chart: shaded range of outcomes, middle line, and money put in ---
    band_df = bands.rename_axis("Years").reset_index()
    band_df["Put in"] = sim["invested_path"].values
    area = alt.Chart(band_df).mark_area(color=BLUE_LIGHT, opacity=0.8).encode(
        x=alt.X("Years:Q", title="Years from today"),
        y=alt.Y("low:Q", title=f"Portfolio value ({dollars})", axis=alt.Axis(format="$,.0f")),
        y2="high:Q",
        tooltip=[alt.Tooltip("Years:Q", format=".1f"),
                 alt.Tooltip("low:Q", title="Bad case", format="$,.0f"),
                 alt.Tooltip("mid:Q", title="Middle case", format="$,.0f"),
                 alt.Tooltip("high:Q", title="Good case", format="$,.0f"),
                 alt.Tooltip("Put in:Q", title="Money put in", format="$,.0f")],
    )
    mid = alt.Chart(band_df).mark_line(color=BLUE, strokeWidth=2).encode(x="Years:Q", y="mid:Q")
    put_in = alt.Chart(band_df).mark_line(color=GRAY, strokeDash=[4, 4], strokeWidth=1.5).encode(
        x="Years:Q", y="Put in:Q")
    st.altair_chart((area + mid + put_in).properties(height=320), width="stretch")
    st.caption("Shaded area: from the bad case to the good case. Blue line: the middle case. "
               "Dashed line: the total money you put in.")

    msg = (f"In plain words: after {horizon} years, most futures put your portfolio between "
           f"<b>{usd(final['low'])}</b> and <b>{usd(final['high'])}</b> in {dollars}. ")
    if goal:
        msg += f"About <b>{pct(sim['prob_goal'])}</b> of futures reach your goal of {usd(goal)}."
    else:
        msg += f"There is about a <b>{pct(sim['prob_loss'])}</b> chance it ends below what you put in."
    st.markdown(f'<div class="callout">{msg}</div>', unsafe_allow_html=True)

    # --- What fees cost (the hidden cost most people miss) ---
    st.markdown("#### What fees cost you")
    st.caption("A fee of 1% sounds small, but it is taken every year from your whole balance, and the money "
               "taken out can no longer grow.")
    fee_rows = []
    for f in [0.0005, 0.005, 0.01, 0.02]:  # 0.05%, 0.5%, 1% and 2% a year
        s_f = simulate_paths(m["daily_returns"], amount, horizon, exp_ret, monthly=monthly,
                             annual_fee=f, inflation=infl)
        cost = s_f["fee_cost_real"] if real else s_f["fee_cost"]
        fee_rows.append({"Yearly fee": f"{f * 100:.2f}%",
                         "Typical ending value": usd((s_f["bands_real"] if real else s_f["bands"]).iloc[-1]["mid"]),
                         "Lost to fees": usd(cost)})
    st.dataframe(pd.DataFrame(fee_rows), hide_index=True, width="stretch")
    your_cost = sim["fee_cost_real"] if real else sim["fee_cost"]
    st.markdown(f'<div class="callout">At your fee of <b>{fee * 100:.2f}%</b> a year, fees take about '
                f'<b>{usd(your_cost)}</b> over {horizon} years ({dollars}), in the middle case. You can look up '
                'a fund\'s fee, called its "expense ratio", on the fund company\'s website or with '
                '<a href="https://www.finra.org/investors/tools-and-calculators/finra-fund-analyzer-overview" target="_blank">FINRA\'s Fund Analyzer</a>.'
                '</div>', unsafe_allow_html=True)

    # --- What to do when markets drop ---
    st.markdown("#### When markets drop")
    st.markdown(f"Drops are part of investing. In the past {m['years']:.0f} years, this portfolio fell as much as "
                f"**{pct(m['max_drawdown'])}** from a high. Selling during a drop turns a temporary paper loss "
                "into a real one. Having an emergency fund (Step 0) is what lets you wait.")
    st.caption("These are simulations, not guarantees. They leave out taxes, and they can be wrong if markets "
               "behave differently than in the past.")

# ==========================================================================
# GLOSSARY, filled in with the client's own numbers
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
        ("Inflation", "Prices rising over time, so the same dollars buy less later. "
                      "'Today's dollars' shows future amounts after inflation."),
        ("Expense ratio (fund fee)", "The yearly fee a fund charges, as a percent of your money in it. "
                                     "Taken automatically, so it is easy to miss."),
        ("Emergency fund", "Cash set aside for surprises, kept somewhere safe and easy to reach. "
                           "FINRA suggests three to six months of living costs."),
    ]
    for i in range(0, len(terms), 3):  # three cards per row
        cols = st.columns(3)
        for col, (term, meaning) in zip(cols, terms[i:i + 3]):
            col.markdown(f'<div class="card"><div class="term">{term}</div>'
                         f'<div class="means">{meaning}</div></div>', unsafe_allow_html=True)
        st.write("")

# ==========================================================================
# STEP 4: Ideas to consider, based on the portfolio and the risk style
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
            "(example mixes of 20%, 40%, 60% and 80% stocks)\n"
            "- FINRA, [Financial Foundations](https://www.finra.org/investors/personal-finance/start-emergency-fund) "
            "(emergency fund and high-interest debt, used in Step 0)\n"
            "- Pew Charitable Trusts, [Even Small Differences in Fees Matter for Retirement Accounts]"
            "(https://www.pew.org/en/research-and-analysis/articles/2018/10/23/even-small-differences-in-fees-matter-for-retirement-accounts) "
            "(used in Step 3)\n\n"
            "The exact limits this tool uses, such as 20% in one company, are teaching settings chosen for "
            "this tool. They are listed and explained in risk_engine.py."
        )
    st.caption("Educational use only, not investment advice. The right mix depends on your full situation, "
               "including your business, your debts and when you need the money. Consider talking with a "
               "licensed financial professional before making changes.")

# ==========================================================================
# STEP 5: A printable summary the client can take home
# ==========================================================================
with summary_tab:
    st.subheader("Your printable summary")
    st.markdown('<div class="step-intro">Everything from Steps 0 to 4 in one short report. Add a name and notes, '
                'then download it. Open the file and use your browser\'s Print button to print it or save it '
                'as a PDF.</div>', unsafe_allow_html=True)

    s1, s2 = st.columns(2)
    client_name = s1.text_input("Client or business name (optional)")
    advisor_name = s2.text_input("Prepared by (optional)")
    notes = st.text_area("Notes and agreed next steps (optional)",
                         placeholder="Example: Build emergency fund to 3 months by June. Meet again in 6 months.")

    # html.escape makes typed text safe to place inside the page.
    esc = html.escape

    def rows(items):
        """Turn a list of (label, value) pairs into table rows."""
        return "".join(f"<tr><td>{esc(a)}</td><td><b>{esc(b)}</b></td></tr>" for a, b in items)

    def checklist(items):
        """Turn readiness or idea items into a list with a status word in front."""
        word = {"consider": "Worth a look", "good": "Looks good", "info": "Good to know"}
        return "".join(f"<li><span class='tag {i['status']}'>{word[i['status']]}</span> "
                       f"<b>{esc(i['title'])}.</b> {esc(i['text'])}</li>" for i in items)

    holdings_rows = "".join(
        f"<tr><td>{esc(t)}</td><td>{esc(types[t])}</td><td>{pct(w)}</td><td>{usd(w * amount)}</td></tr>"
        for t, w in weights.items())
    next_steps = [i["title"] for i in ready_items + ideas if i["status"] == "consider"]
    next_steps.append("Review your mix on a regular schedule, such as once a year")
    goal_line = (f"<tr><td>Chance of reaching {usd(goal)} (today's dollars)</td>"
                 f"<td><b>{pct(sim['prob_goal'])}</b></td></tr>") if goal else ""

    report = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Portfolio Risk Summary{(' - ' + esc(client_name)) if client_name else ''}</title>
<style>
 body {{font-family: Arial, Helvetica, sans-serif; color:#191919; max-width:800px; margin:24px auto; padding:0 20px;
        font-size:11pt; line-height:1.4;}}
 h1 {{color:#0e3d7e; font-size:20pt; margin:0 0 4px 0;}}
 h2 {{color:#0e3d7e; font-size:13pt; border-bottom:2px solid #dbe8fb; padding-bottom:3px; margin:18px 0 8px 0;}}
 .meta {{color:#5b6474; font-size:9.5pt;}}
 table {{border-collapse:collapse; width:100%;}} td, th {{padding:4px 8px; border-bottom:1px solid #e3e8f0;
        text-align:left; vertical-align:top;}} th {{background:#f4f6fa;}}
 ul {{padding-left:18px; margin:4px 0;}} li {{margin-bottom:5px;}}
 .tag {{font-size:8.5pt; font-weight:bold; padding:1px 6px; border-radius:8px;}}
 .tag.consider {{background:#fff1e0; color:#8a4b00;}} .tag.good {{background:#e3f5e6; color:#0b6b1d;}}
 .tag.info {{background:#e6effc; color:#0e3d7e;}}
 .box {{background:#f4f6fa; border-left:4px solid #1b64be; padding:8px 12px; margin:6px 0;}}
 .small {{color:#5b6474; font-size:9pt;}}
 @media print {{ body {{margin:0;}} h2 {{break-after:avoid;}} }}
</style></head><body>
<h1>Portfolio Risk Summary</h1>
<div class="meta">{('For: ' + esc(client_name) + ' &middot; ') if client_name else ''}{('Prepared by: ' + esc(advisor_name) + ' &middot; ') if advisor_name else ''}Date: {pd.Timestamp.today():%B %d, %Y} &middot; Market data through {last_date:%B %d, %Y}</div>

<h2>1. Ready to invest?</h2>
<div class="box">{esc(ready_verdict)}</div>
<ul>{checklist(ready_items)}</ul>

<h2>2. Risk style</h2>
<table>{rows([("Risk style", f"{label} (score {score} of 9)"),
              ("Usual yearly swing for this style", f"{pct(lo)} to {pct(hi)}"),
              ("This portfolio's yearly swing", pct(m["ann_vol"]))])}</table>

<h2>3. The portfolio</h2>
<table><tr><th>Ticker</th><th>What it is</th><th>Share</th><th>Dollars</th></tr>{holdings_rows}</table>
<p class="small">Total {usd(amount)}. Stocks {pct(mix["Stocks"])}, bonds and cash {pct(mix["Bonds & cash"])},
other {pct(mix["Other (gold, real estate)"])}.</p>

<h2>4. How this mix behaved over the past {m["years"]:.0f} years</h2>
<table>{rows([("Average yearly return", pct(m["cagr"])),
              ("Typical yearly swing (volatility)", pct(m["ann_vol"])),
              ("Worst drop from a high", pct(m["max_drawdown"])),
              ("Bad day, about 1 in 20 (Value at Risk)", usd(m["var95_dollars"])),
              ("Average loss on those worst days (Expected Shortfall)", usd(m["cvar95_dollars"]))])}</table>

<h2>5. What could happen in {horizon} years</h2>
<p class="small">Plan: {usd(amount)} to start, {usd(monthly)} a month. Assumptions: {exp_ret * 100:.1f}% average
yearly return, {fee * 100:.2f}% yearly fees, {infl * 100:.1f}% inflation. Amounts in {dollars}.</p>
<table>{rows([("Bad case (1 in 20 did worse)", usd(final["low"])),
              ("Middle case", usd(final["mid"])),
              ("Good case (1 in 20 did better)", usd(final["high"])),
              ("Total money put in", usd(sim["invested"])),
              ("Chance of ending below what was put in", pct(sim["prob_loss"])),
              ("Lost to fees, middle case", usd(your_cost))])}{goal_line}</table>

<h2>6. Ideas to consider</h2>
<ul>{checklist([i for i in ideas if i["status"] != "info"])}</ul>

<h2>7. To discuss and next steps</h2>
<ul>{"".join(f"<li>{esc(x)}</li>" for x in next_steps)}</ul>
{('<div class="box"><b>Notes:</b><br>' + esc(notes).replace(chr(10), '<br>') + '</div>') if notes else ''}

<h2>Where to get licensed help</h2>
<ul>
<li>Check a broker's background: FINRA BrokerCheck, brokercheck.finra.org</li>
<li>Check an investment adviser's background: SEC Investment Adviser Public Disclosure, adviserinfo.sec.gov</li>
</ul>
<p class="small">Sources for the guidance in this tool: SEC, Beginners' Guide to Asset Allocation, Diversification,
and Rebalancing (investor.gov); FINRA, Concentrate on Concentration Risk and Financial Foundations (finra.org);
Vanguard LifeStrategy Funds (investor.vanguard.com); Pew Charitable Trusts, Even Small Differences in Fees Matter
for Retirement Accounts (pew.org). Market data from Yahoo Finance.</p>
<p class="small"><b>Educational use only, not investment advice.</b> Past results do not guarantee future results.
Simulations leave out taxes and can be wrong if markets behave differently than in the past.</p>
</body></html>"""

    file_name = "portfolio_summary" + (("_" + "".join(c for c in client_name if c.isalnum())) if client_name else "")
    st.download_button("Download the summary", data=report, file_name=f"{file_name}.html",
                       mime="text/html", type="primary")
    st.caption("Preview:")
    # Show the page inside the app. Typed text was made safe with html.escape above.
    if hasattr(st, "iframe"):       # newer Streamlit versions
        st.iframe(report, height=900)
    else:                           # older Streamlit versions
        components.html(report, height=900, scrolling=True)
