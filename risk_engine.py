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
                   expected_annual_return: float, monthly: float = 0.0,
                   annual_fee: float = 0.0, inflation: float = 0.0,
                   goal: float = None, n_paths: int = 2000, seed: int = 42) -> dict:
    """Build 2,000 possible futures and summarize them.

    How it works, step by step:
    1. Take the portfolio's real past daily returns. These carry its real
       ups and downs, including its worst days.
    2. Remove the past average return and put in the expected return the user
       chose instead. Why: a few strong years should not be assumed to repeat
       forever. This keeps the real swings but uses a sensible average.
    3. Build each future month by month: pick 21 past trading days at random
       (about one month), compound them, take out the fund fees, then add the
       monthly deposit. Picking past days at random is called "bootstrapping".
    4. Report the bad case (5th percentile), the middle case (median) and the
       good case (95th percentile), in future dollars and in today's dollars
       (after inflation).

    Limits: it assumes the future swings look like the past ones. It leaves out
    taxes and any trend from one day to the next.
    """
    # A fixed "seed" makes the random draws the same every time, so results don't jump around.
    rng = np.random.default_rng(seed)

    months = int(years * 12)        # number of monthly steps
    days_per_month = 21             # 21 trading days x 12 months = 252 days in a year

    # Turn the yearly expected return into the matching daily return.
    # Example: 6% a year -> about 0.023% a day, because 1.00023^252 is about 1.06.
    target_daily = (1 + expected_annual_return) ** (1 / TRADING_DAYS) - 1

    # Keep the real swings, but center them on the chosen average.
    adjusted = daily_returns.values - daily_returns.values.mean() + target_daily

    # Fund fees are charged as a small share of your balance every year.
    # Example: a 0.5% fee keeps 99.5% of the balance each year. This is the monthly version.
    fee_keep_month = (1 - annual_fee) ** (1 / 12)

    # Start every future at the client's starting amount. We track two copies:
    # one with fees and one without, so we can show what the fees cost.
    with_fee = np.full(n_paths, float(amount))
    no_fee = np.full(n_paths, float(amount))
    snaps = [with_fee.copy()]  # the balance at the end of each month, for the chart

    for _ in range(months):
        # One month of random past days for each of the 2,000 futures.
        draw = rng.choice(adjusted, size=(n_paths, days_per_month), replace=True)
        growth = np.prod(1 + draw, axis=1)                        # how much each future grew this month
        with_fee = with_fee * growth * fee_keep_month + monthly   # grow, pay the fee, add the deposit
        no_fee = no_fee * growth + monthly                        # same market, no fee
        snaps.append(with_fee.copy())

    snaps = np.array(snaps)                      # rows = months, columns = futures
    t_years = np.arange(months + 1) / 12         # x-axis in years
    deflate = (1 + inflation) ** t_years         # how much prices have risen by each month

    def band_table(values):
        """Bad (5%), middle (50%) and good (95%) outcome for each month."""
        b = np.percentile(values, [5, 50, 95], axis=1)
        return pd.DataFrame(b.T, columns=["low", "mid", "high"], index=t_years)

    invested = amount + monthly * months         # total money the client puts in
    end = with_fee                               # each future's final value
    end_real = end / deflate[-1]                 # the same, in today's dollars
    fee_cost = float(np.median(no_fee - with_fee))  # typical dollars lost to fees

    return {
        "bands": band_table(snaps),                           # in future dollars
        "bands_real": band_table(snaps / deflate[:, None]),   # in today's dollars
        "invested_path": pd.Series(amount + monthly * np.arange(months + 1), index=t_years),
        "invested": invested,
        # Share of futures that end below the total money put in.
        "prob_loss": float((end < invested).mean()),
        # Share of futures that end 20% or more below the money put in.
        "prob_big_loss": float((end < 0.8 * invested).mean()),
        # Share of futures that reach the goal, measured in today's dollars.
        "prob_goal": float((end_real >= goal).mean()) if goal else None,
        "fee_cost": fee_cost,
        "fee_cost_real": fee_cost / deflate[-1],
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


# --------------------------------------------------------------------------
# STEP 5: Suggestions - simple checks that point out what is worth a look
# --------------------------------------------------------------------------
# These are teaching checks, not investment advice. They are based on ideas from:
# - the SEC's "Beginners' Guide to Asset Allocation, Diversification, and Rebalancing"
# - FINRA's "Concentrate on Concentration Risk"
# - the stock/bond mixes Vanguard publishes for its LifeStrategy funds
#   (20%, 40%, 60% and 80% stocks).

# What kind of investment each common ticker is. A ticker not on this list is
# looked up online; if that fails, we treat it as an individual stock.
KNOWN_TYPES = {
    # Broad US stock funds (each holds hundreds or thousands of companies)
    **{t: "US stock fund" for t in ["VOO", "SPY", "IVV", "VTI", "ITOT", "SCHB", "SCHX", "RSP", "SPLG", "VV", "IWM", "IJH", "VB", "VO"]},
    # Stock funds that invest outside the US
    **{t: "International stock fund" for t in ["VXUS", "VEA", "VWO", "IEFA", "IEMG", "EFA", "EEM", "IXUS", "SCHF", "SPDW"]},
    # Stock funds focused on one area, such as technology (less spread out)
    **{t: "Focused stock fund" for t in ["QQQ", "QQQM", "XLK", "VGT", "XLF", "XLE", "XLV", "SMH", "SOXX", "ARKK", "VNQI"]},
    # Bond and cash-like funds (usually move less than stocks)
    **{t: "Bond or cash fund" for t in ["BND", "AGG", "BNDX", "TLT", "IEF", "SHY", "VGIT", "VGSH", "SCHZ", "BSV", "BIV",
                                         "LQD", "MUB", "TIP", "VTIP", "SGOV", "BIL", "SHV", "VCIT", "VCSH"]},
    # Gold and other commodities
    **{t: "Gold or commodity" for t in ["GLD", "IAU", "GLDM", "SLV", "DBC", "PDBC"]},
    # Real estate funds
    **{t: "Real estate fund" for t in ["VNQ", "SCHH", "IYR", "XLRE"]},
}

# Which types count as "stocks" when we add up the stock share of a portfolio.
STOCK_TYPES = {"US stock fund", "International stock fund", "Focused stock fund", "Individual stock", "Other stock fund"}
BOND_TYPES = {"Bond or cash fund"}

# Teaching ranges for the share of money in stocks, built around Vanguard's
# example mixes: about 20-40% stocks (conservative), about 60% (moderate),
# about 80% (growth). Not a rule, just a starting point for a conversation.
STOCK_RANGE = {
    "Conservative": (0.20, 0.45),
    "Moderate": (0.45, 0.75),
    "Aggressive": (0.70, 1.00),
}

# Example mixes made of three broad, low-cost funds, one for each risk style.
# VTI = all US stocks, VXUS = stocks outside the US, BND = US bonds.
# They follow the 40/60, 60/40 and 80/20 stock/bond splits above.
EXAMPLE_MIXES = {
    "Conservative": {"VTI": 28.0, "VXUS": 12.0, "BND": 60.0},
    "Moderate": {"VTI": 42.0, "VXUS": 18.0, "BND": 40.0},
    "Aggressive": {"VTI": 56.0, "VXUS": 24.0, "BND": 20.0},
}


def classify(ticker: str, quote_type: str = None) -> str:
    """Say what kind of investment a ticker is, in plain words."""
    if ticker in KNOWN_TYPES:
        return KNOWN_TYPES[ticker]
    if quote_type in ("ETF", "MUTUALFUND"):
        return "Other stock fund"  # a fund we don't recognize; we assume it holds stocks
    return "Individual stock"


def mix_by_type(weights: pd.Series, types: dict) -> dict:
    """Add up the share of money in stocks, in bonds/cash, and in everything else."""
    stocks = sum(w for t, w in weights.items() if types[t] in STOCK_TYPES)
    bonds = sum(w for t, w in weights.items() if types[t] in BOND_TYPES)
    return {"Stocks": stocks, "Bonds & cash": bonds, "Other (gold, real estate)": 1 - stocks - bonds}


def build_suggestions(weights: pd.Series, types: dict, profile: str,
                      vol_range: tuple, metrics: dict) -> list:
    """Run simple checks and return a list of suggestions.

    Each suggestion has:
    - status: "consider" (worth a closer look), "good" (looks fine) or "info" (good to know)
    - title:  one short line
    - text:   a plain-English explanation
    """
    out = []
    mix = mix_by_type(weights, types)
    stock_share = mix["Stocks"]
    bond_share = mix["Bonds & cash"]
    lo, hi = STOCK_RANGE[profile]

    # Check 1: is the stock share in line with the client's risk style?
    if stock_share > hi + 1e-9:
        out.append({"status": "consider", "title": "More stocks than usual for your risk style",
                    "text": f"About {stock_share:.0%} of your money is in stocks. Example mixes for a "
                            f"{profile.lower()} investor hold about {lo:.0%} to {hi:.0%}. Stocks grow more over "
                            "time but fall harder in bad years. Bonds usually move less and can soften the drops."})
    elif stock_share < lo - 1e-9:
        out.append({"status": "consider", "title": "Fewer stocks than usual for your risk style",
                    "text": f"About {stock_share:.0%} of your money is in stocks. Example mixes for a "
                            f"{profile.lower()} investor hold about {lo:.0%} to {hi:.0%}. That is calmer, but your "
                            "money may grow more slowly than you need."})
    else:
        out.append({"status": "good", "title": "Your stock share fits your risk style",
                    "text": f"About {stock_share:.0%} of your money is in stocks, inside the example range of "
                            f"{lo:.0%} to {hi:.0%} for a {profile.lower()} investor."})

    # Check 2: is too much money in a single company?
    big = sorted([(t, w) for t, w in weights.items() if types[t] == "Individual stock" and w >= 0.20],
                 key=lambda x: -x[1])
    if big:
        names = ", ".join(f"{t} ({w:.0%})" for t, w in big)
        t, w = big[0]  # use the largest one as the worked example
        out.append({"status": "consider",
                    "title": "A lot of your money is in " + ("one company" if len(big) == 1 else "a few companies"),
                    "text": f"Holdings of 20% or more: {names}. Example: if {t} fell 50%, your whole portfolio "
                            f"would drop about {w * 0.5:.1%} from that alone. FINRA calls this concentration risk."})
    elif any(types[t] == "Individual stock" for t in weights.index):
        out.append({"status": "good", "title": "No single company dominates",
                    "text": "Each individual company is less than 20% of your money, so one bad surprise "
                            "can't sink the whole portfolio."})

    # Check 3: only a few individual stocks and no funds?
    n_single = sum(types[t] == "Individual stock" for t in weights.index)
    if n_single == len(weights) and n_single < 10:
        out.append({"status": "consider", "title": "Only a few companies, and no funds",
                    "text": f"You own {n_single} individual compan{'y' if n_single == 1 else 'ies'}. A single broad "
                            "fund such as VOO holds about 500 large US companies, and VTI holds thousands, so one "
                            "company's bad news matters much less."})

    # Check 4: any bonds or cash?
    if bond_share == 0 and profile != "Aggressive":
        out.append({"status": "consider", "title": "No bonds or cash",
                    "text": "Your portfolio has no bonds or cash. According to the SEC's beginner guide, holding "
                            "different kinds of investments that rise and fall at different times can help "
                            "protect against big losses. A bond fund such as BND is one common way to add them."})
    elif bond_share == 0:
        out.append({"status": "info", "title": "No bonds or cash",
                    "text": "That is common for an aggressive investor with a long time horizon. Keep enough cash "
                            "outside this portfolio for emergencies and for your business."})

    # Check 5: are all the stocks in the US?
    if stock_share > 0 and not any(types[t] == "International stock fund" for t in weights.index):
        out.append({"status": "info", "title": "All your stocks are US stocks",
                    "text": "FINRA suggests spreading money within each kind of investment too, not just across "
                            "kinds. A fund of companies outside the US, such as VXUS, is one way to do that."})

    # Check 6: the same companies owned twice?
    singles = [t for t in weights.index if types[t] == "Individual stock"]
    broad = [t for t in weights.index if types[t] in ("US stock fund", "Focused stock fund")]
    if singles and broad:
        out.append({"status": "info", "title": "You may own some companies twice",
                    "text": f"If {', '.join(singles)} {'is a' if len(singles) == 1 else 'are'} large US "
                            f"compan{'y' if len(singles) == 1 else 'ies'}, your fund ({', '.join(broad)}) likely "
                            f"already holds {'it' if len(singles) == 1 else 'them'}. FINRA notes that this kind of overlap makes your real exposure "
                            "bigger than it looks."})

    # Check 7: do the holdings move together?
    if len(weights) > 1:
        corr = metrics["correlation"].values
        n = len(corr)
        avg = (corr.sum() - n) / (n * n - n)  # average of every pair, leaving out each holding with itself
        if avg > 0.7:
            out.append({"status": "consider", "title": "Your holdings tend to move together",
                        "text": f"On average they move together {avg:.2f} on a scale of -1 to 1. When one falls, "
                                "the others usually fall too, so they don't cushion each other much."})
        elif avg < 0.4:
            out.append({"status": "good", "title": "Your holdings often move differently",
                        "text": f"Their average correlation is {avg:.2f} on a scale of -1 to 1. When one has a bad "
                                "day, others often don't, which smooths out your results."})

    # Check 8: does one holding cause most of the risk?
    rc = metrics["risk_contribution"]
    top = rc.idxmax()
    if len(weights) > 1 and rc[top] > 0.5 and rc[top] > 1.5 * weights[top]:
        out.append({"status": "consider", "title": f"{top} causes most of your ups and downs",
                    "text": f"{top} is {weights[top]:.0%} of your money but about {rc[top]:.0%} of your risk. "
                            "Its price jumps around more than your other holdings."})

    # Check 9: does the yearly swing fit the risk style?
    vlo, vhi = vol_range
    vol = metrics["ann_vol"]
    if vol > vhi:
        out.append({"status": "consider", "title": "Bigger swings than your risk style suggests",
                    "text": f"Your portfolio's typical yearly swing is {vol:.0%}, above the {vlo:.0%} to {vhi:.0%} "
                            "teaching range for your style."})

    # Check 10: a reminder about rebalancing, always shown.
    out.append({"status": "info", "title": "Check your mix on a regular schedule",
                "text": "Over time some investments grow faster than others, and your mix drifts. The SEC calls "
                        "putting it back in line \"rebalancing.\" Checking on a set schedule, such as once a "
                        "year, keeps your mix close to your plan."})

    # Show the items worth a look first, then the good news, then the general tips.
    order = {"consider": 0, "good": 1, "info": 2}
    return sorted(out, key=lambda s: order[s["status"]])


# --------------------------------------------------------------------------
# STEP 0: Am I ready to invest?
# --------------------------------------------------------------------------
# Based on FINRA's "Financial Foundations" guidance: build an emergency fund of
# three to six months of expenses, and pay down high-interest debt, because the
# interest you save can beat what most investments earn.
# The business cash setting (3 months) is a teaching setting chosen for this tool.
def readiness_check(emergency_months: float, business_months: float,
                    high_interest_debt: bool, need_soon: bool) -> list:
    """Return a list of readiness items, each with a status, a title and plain text."""
    out = []

    # 1. Personal emergency fund
    if emergency_months >= 3:
        out.append({"status": "good", "title": "Personal emergency fund",
                    "text": f"You have about {emergency_months:g} months of living costs saved. FINRA suggests "
                            "three to six months, so you have a cushion if something unexpected happens."})
    else:
        out.append({"status": "consider", "title": "Build your emergency fund first",
                    "text": f"You have about {emergency_months:g} months saved. FINRA suggests three to six months "
                            "of living costs in a safe, easy-to-reach account. Without it, a surprise bill could "
                            "force you to sell investments at a bad time or borrow."})

    # 2. Cash for the business
    if business_months >= 3:
        out.append({"status": "good", "title": "Cash for your business",
                    "text": f"Your business could cover about {business_months:g} months of bills with cash on "
                            "hand. That protects your investments from being used to cover the business."})
    else:
        out.append({"status": "consider", "title": "Keep more cash in the business",
                    "text": f"Your business could cover about {business_months:g} months of bills. For many owners, "
                            "a slow season or a late-paying customer is the first emergency. This tool uses 3 months "
                            "as a starting point to discuss with your advisor."})

    # 3. High-interest debt
    if high_interest_debt:
        out.append({"status": "consider", "title": "Pay down high-interest debt",
                    "text": "Paying off a credit card that charges 20% a year saves you that 20%, like a "
                            "guaranteed return. FINRA notes that the money saved this way can be more than most "
                            "investments earn."})
    else:
        out.append({"status": "good", "title": "No high-interest debt",
                    "text": "Good. You are not paying high interest that would eat into what your investments earn."})

    # 4. Will the money be needed soon?
    if need_soon:
        out.append({"status": "consider", "title": "Money needed within 2 years",
                    "text": "Money you need soon is usually kept out of stocks, because a bad year could leave you "
                            "short right when you need it. A savings account, CD or short-term bond fund is steadier."})
    else:
        out.append({"status": "good", "title": "This money can stay invested",
                    "text": "You don't expect to need it for at least 2 years, so you have time to ride out drops."})

    return out
