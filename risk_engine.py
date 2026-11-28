"""
risk_engine.py - the "calculator" behind the Portfolio Risk Explorer.

WHAT THIS FILE DOES (in plain words)
This file does all the math. It does NOT draw anything on the screen.
app.py (the other file) asks this file for numbers, then shows them.
Keeping the math here lets us test it on its own and makes each step easy to read.

WORDS YOU WILL SEE
- price:        what one share costs at the end of a trading day.
- return:       how much a price went up or down, as a percent. +0.01 means +1%.
- weight:       the share of your money in one holding. 0.30 means 30%.
- trading days: days the stock market is open. There are about 252 in a year.
"""

# "import" brings in ready-made tools so we don't have to write them ourselves.
import numpy as np   # numpy: fast math on long lists of numbers
import pandas as pd  # pandas: tables of data, like a spreadsheet inside Python

# The stock market is open about 252 days a year (weekends and holidays are closed).
# We use this number to turn daily figures into yearly ones.
TRADING_DAYS = 252


# --------------------------------------------------------------------------
# STEP 1: Clean up the percentages the client typed in
# --------------------------------------------------------------------------
def normalize_weights(weights: dict) -> pd.Series:
    """Turn the client's percentages (like 30, 25, 25, 20) into
    fractions that add up to exactly 1 (0.30, 0.25, 0.25, 0.20)."""
    s = pd.Series(weights, dtype=float)  # put the numbers in a labeled list
    s = s[s > 0]                         # drop any holding set to 0% or less
    if s.empty or s.sum() <= 0:          # nothing left? stop with a clear message
        raise ValueError("Enter at least one holding with a positive percentage.")
    return s / s.sum()                   # divide by the total so they add up to 1


# --------------------------------------------------------------------------
# STEP 2: Measure what the portfolio actually did in the past
# --------------------------------------------------------------------------
def compute_metrics(prices: pd.DataFrame, weights: pd.Series, amount: float) -> dict:
    """Use real past prices to measure growth and risk for this mix of holdings.

    We assume the portfolio is "rebalanced" every day, meaning it always
    keeps the same percentages the client chose.
    """
    # Keep only the holdings the client picked, and only days where all of them have a price.
    prices = prices[weights.index].dropna()

    # Daily return for each holding: (today's price / yesterday's price) - 1.
    # Example: $100 yesterday, $102 today -> +0.02 (a 2% gain).
    asset_returns = prices.pct_change().dropna()

    # Portfolio's daily return = each holding's return times its weight, added up.
    # Example: 30% in a stock that rose 2% adds 0.30 x 2% = 0.6% to the portfolio.
    port = asset_returns.dot(weights.values)

    # Growth of $1: multiply (1 + each day's return) one day after another.
    # This is compounding: gains build on earlier gains.
    growth = (1 + port).cumprod()

    # How many years of data we used (number of trading days / 252).
    years = len(port) / TRADING_DAYS

    # Total return over the whole period. 0.88 means $1 became $1.88, so +88%.
    total_return = growth.iloc[-1] - 1

    # Average yearly return (the "compound annual growth rate").
    # It is the steady yearly rate that would turn $1 into the final value.
    cagr = growth.iloc[-1] ** (1 / years) - 1

    # Volatility: how much the daily returns jump around (their standard deviation),
    # scaled up to a full year. Multiplying by the square root of 252 is the
    # standard way to turn daily swings into yearly swings.
    ann_vol = port.std() * np.sqrt(TRADING_DAYS)

    # Drawdown: on each day, how far the value sits below its highest point so far.
    # cummax() keeps a running record of the highest value reached.
    drawdown = growth / growth.cummax() - 1
    max_drawdown = drawdown.min()      # the deepest drop (a negative number)
    max_dd_date = drawdown.idxmin()    # the day that deepest drop bottomed out

    # Value at Risk (VaR) at 95%: sort all the daily returns and find the one
    # where only 5% of days were worse. That is a "bad day, about 1 in 20".
    cutoff = np.percentile(port, 5)
    var95 = -cutoff                    # flip the sign so a loss shows as a positive amount

    # Expected Shortfall (CVaR): the AVERAGE of those worst 5% of days.
    # It answers "when a bad day does happen, how bad is it on average?"
    cvar95 = -port[port <= cutoff].mean()

    # Risk contribution: how much of the portfolio's total swing comes from each holding.
    # A small position in a very jumpy stock can cause a big share of the risk.
    cov = asset_returns.cov().values * TRADING_DAYS  # how holdings move together, per year
    w = weights.values
    port_var = w @ cov @ w                            # the portfolio's total variance
    contrib = w * (cov @ w) / port_var                # each holding's share (adds up to 1)
    risk_contrib = pd.Series(contrib, index=weights.index)

    # Send every result back to app.py in one labeled package.
    return {
        "growth": growth * amount,            # dollar value of the investment over time
        "drawdown": drawdown,                 # % below the previous high, each day
        "daily_returns": port,                # the portfolio's daily returns
        "total_return": total_return,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "max_drawdown": max_drawdown,
        "max_drawdown_date": max_dd_date,
        "var95_pct": var95,
        "var95_dollars": var95 * amount,      # turn the % into dollars for this client
        "cvar95_pct": cvar95,
        "cvar95_dollars": cvar95 * amount,
        "risk_contribution": risk_contrib,
        "correlation": asset_returns.corr(),  # -1 to +1: how closely each pair moves together
        "years": years,
    }


# --------------------------------------------------------------------------
# STEP 3: Imagine many possible futures (a "simulation")
# --------------------------------------------------------------------------
def simulate_paths(daily_returns: pd.Series, amount: float, years: int,
                   expected_annual_return: float, n_paths: int = 2000,
                   seed: int = 42) -> dict:
    """Build 2,000 possible futures and summarize them.

    How it works, step by step:
    1. Take the portfolio's real past daily returns. These carry its real
       ups and downs, including its worst days.
    2. Remove the past average return and put in the expected return the user
       chose instead. Why: a few strong years should not be assumed to repeat
       forever. This keeps the real swings but uses a sensible average.
    3. Build each future by picking past days at random, over and over
       (this is called "bootstrapping"), and compounding them.
    4. Report the bad case (5th percentile), the middle case (median) and the
       good case (95th percentile).

    Limits: it assumes the future swings look like the past ones. It ignores
    fees, taxes, inflation and any trend from one day to the next.
    """
    # A fixed "seed" makes the random draws the same every time, so results don't jump around.
    rng = np.random.default_rng(seed)

    # Number of trading days in the chosen time horizon (for example 5 years x 252).
    days = int(round(years * TRADING_DAYS))

    # Turn the yearly expected return into the matching daily return.
    # Example: 6% a year -> about 0.023% a day, because 1.00023^252 is about 1.06.
    target_daily = (1 + expected_annual_return) ** (1 / TRADING_DAYS) - 1

    # Keep the real swings, but center them on the chosen average.
    adjusted = daily_returns.values - daily_returns.values.mean() + target_daily

    # Draw random past days to build 2,000 futures (rows) of 'days' length (columns).
    sample = rng.choice(adjusted, size=(n_paths, days), replace=True)

    # Compound each future starting from the client's dollar amount.
    paths = amount * np.cumprod(1 + sample, axis=1)

    # For every day, find the bad (5%), middle (50%) and good (95%) outcomes.
    bands = np.percentile(paths, [5, 50, 95], axis=0)
    table = pd.DataFrame(
        bands.T,
        columns=["low", "mid", "high"],
        index=np.arange(1, days + 1) / TRADING_DAYS,  # x-axis in years
    )

    ending = paths[:, -1]  # each future's final value
    return {
        "bands": table,
        # Share of futures that end below what the client started with.
        "prob_loss": float((ending < amount).mean()),
        # Share of futures that end down 20% or more.
        "prob_big_loss": float((ending < 0.8 * amount).mean()),
    }


# --------------------------------------------------------------------------
# STEP 4: A short quiz about how much risk the client is comfortable with
# --------------------------------------------------------------------------
# Each answer earns 1, 2 or 3 points. More points = more comfortable with risk.
QUESTIONS = {
    "horizon": {
        "text": "How long before you need this money?",
        "options": {"Less than 3 years": 1, "3 to 10 years": 2, "More than 10 years": 3},
    },
    "drop": {
        "text": "Your investments fall 20% in one year. What do you do?",
        "options": {"Sell to stop further losses": 1, "Hold and wait": 2, "Buy more at the lower price": 3},
    },
    "goal": {
        "text": "What matters most to you?",
        "options": {"Protecting what I have": 1, "A balance of growth and safety": 2, "Growing as much as possible": 3},
    },
}


def risk_profile(answers: dict) -> tuple:
    """Add up the quiz points and return a label, the score, and a
    yearly-swing range that usually fits that label.

    The ranges are teaching guidelines chosen for this tool, not an
    industry standard and not investment advice.
    """
    score = sum(answers.values())  # lowest possible is 3, highest is 9
    if score <= 4:
        return "Conservative", score, (0.00, 0.10)  # swings up to about 10% a year
    if score <= 6:
        return "Moderate", score, (0.10, 0.18)      # about 10% to 18% a year
    return "Aggressive", score, (0.18, 0.30)        # about 18% to 30% a year
