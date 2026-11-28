"""Portfolio risk calculations for the SBDC Portfolio Risk Explorer.

All functions are pure (no Streamlit or network calls) so they can be tested
separately from the dashboard.
"""

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def normalize_weights(weights: dict) -> pd.Series:
    """Turn user-entered percentages into weights that sum to 1."""
    s = pd.Series(weights, dtype=float)
    s = s[s > 0]
    if s.empty or s.sum() <= 0:
        raise ValueError("Enter at least one holding with a positive percentage.")
    return s / s.sum()


def portfolio_daily_returns(prices: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Daily portfolio return, assuming the weights are rebalanced each day."""
    prices = prices[weights.index].dropna()
    asset_returns = prices.pct_change().dropna()
    return asset_returns.dot(weights.values)


def compute_metrics(prices: pd.DataFrame, weights: pd.Series, amount: float) -> dict:
    """Historical risk and return metrics for a fixed-weight portfolio."""
    prices = prices[weights.index].dropna()
    asset_returns = prices.pct_change().dropna()
    port = asset_returns.dot(weights.values)

    growth = (1 + port).cumprod()
    years = len(port) / TRADING_DAYS
    total_return = growth.iloc[-1] - 1
    cagr = growth.iloc[-1] ** (1 / years) - 1

    ann_vol = port.std() * np.sqrt(TRADING_DAYS)

    drawdown = growth / growth.cummax() - 1
    max_drawdown = drawdown.min()
    max_dd_date = drawdown.idxmin()

    # Historical one-day 95% VaR and CVaR (expected loss on the worst 5% of days)
    cutoff = np.percentile(port, 5)
    var95 = -cutoff
    cvar95 = -port[port <= cutoff].mean()

    # Risk contribution: share of total portfolio variance coming from each asset
    cov = asset_returns.cov().values * TRADING_DAYS
    w = weights.values
    port_var = w @ cov @ w
    contrib = w * (cov @ w) / port_var
    risk_contrib = pd.Series(contrib, index=weights.index)

    return {
        "growth": growth * amount,            # dollar value over time
        "drawdown": drawdown,
        "daily_returns": port,
        "total_return": total_return,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "max_drawdown": max_drawdown,
        "max_drawdown_date": max_dd_date,
        "var95_pct": var95,
        "var95_dollars": var95 * amount,
        "cvar95_pct": cvar95,
        "cvar95_dollars": cvar95 * amount,
        "risk_contribution": risk_contrib,
        "correlation": asset_returns.corr(),
        "years": years,
    }


def simulate_paths(daily_returns: pd.Series, amount: float, years: int,
                   n_paths: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Bootstrap simulation: resample past daily portfolio returns to build many
    possible futures. Returns percentile bands of dollar value by day.

    Assumes future daily returns look like the past sample. It ignores
    changes in market conditions and any short-term patterns in returns.
    """
    rng = np.random.default_rng(seed)
    days = int(round(years * TRADING_DAYS))
    sample = rng.choice(daily_returns.values, size=(n_paths, days), replace=True)
    paths = amount * np.cumprod(1 + sample, axis=1)
    bands = np.percentile(paths, [5, 50, 95], axis=0)
    return pd.DataFrame(
        bands.T,
        columns=["Downside (5th pct)", "Typical (median)", "Upside (95th pct)"],
        index=np.arange(1, days + 1) / TRADING_DAYS,
    )


QUESTIONS = {
    "horizon": {
        "text": "How long before you need this money?",
        "options": {"Less than 3 years": 1, "3 to 10 years": 2, "More than 10 years": 3},
    },
    "drop": {
        "text": "Your portfolio falls 20% in one year. What do you do?",
        "options": {"Sell to avoid more losses": 1, "Hold and wait": 2, "Buy more at lower prices": 3},
    },
    "goal": {
        "text": "What matters most to you?",
        "options": {"Protect what I have": 1, "Balance growth and safety": 2, "Maximize growth": 3},
    },
}


def risk_profile(answers: dict) -> tuple:
    """Return (label, total_score, teaching_volatility_band).

    The volatility bands are illustrative teaching ranges, not investment advice.
    """
    score = sum(answers.values())
    if score <= 4:
        return "Conservative", score, (0.00, 0.10)
    if score <= 6:
        return "Moderate", score, (0.10, 0.18)
    return "Aggressive", score, (0.18, 0.30)
