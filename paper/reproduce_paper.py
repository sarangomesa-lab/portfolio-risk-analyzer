"""
reproduce_paper.py - recreates every number, table and figure in the paper
"Portfolio Risk Explorer: A Live, Plain-Language Risk Analysis Tool for SBDC Clients".

HOW TO RUN (from the top folder of the repository):
    pip install -r requirements.txt matplotlib
    python paper/reproduce_paper.py

It downloads prices from Yahoo Finance for the period used in the paper
(ten years ending November 27, 2026), runs the case study, the projections,
the VaR backtest and the block-bootstrap check, prints the results, and saves
the four figures in the paper/ folder.

Note: Yahoo Finance revises adjusted prices when new dividends are paid, so
results downloaded on a later date can differ slightly in the last decimals.
"""
import math
import os
import sys

import numpy as np
import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))      # so we can import risk_engine.py from the repo root
from risk_engine import (TRADING_DAYS, build_suggestions, classify, compute_metrics,   # noqa: E402
                         normalize_weights, readiness_check, risk_profile, simulate_paths)

# ---------------- Settings used in the paper ----------------
END = "2026-11-28"                                   # Yahoo's end date is exclusive: data through Nov 27, 2026
SHARES = {"VOO": 50, "AAPL": 60, "NVDA": 150, "TSLA": 25}   # the fictional client's holdings
EXAMPLE_MIX = {"VTI": 42, "VXUS": 18, "BND": 40}            # example moderate (60/40) mix
PLAN = dict(years=15, monthly=600, fee=0.0005, inflation=0.03, goal=250_000)
EXPECTED = {"current": 0.07, "moderate": 0.05}       # illustrative expected returns
WINDOW = 250                                         # backtest estimation window (trading days)


def download(tickers):
    """Ten years of adjusted daily closing prices."""
    start = (pd.Timestamp(END) - pd.DateOffset(years=10)).strftime("%Y-%m-%d")
    raw = yf.download(list(tickers), start=start, end=END, auto_adjust=True, progress=False)
    return raw["Close"].dropna()


def last_five_years(prices):
    """Keep the five years ending on the last date, as the dashboard does."""
    cut = prices.index[-1] - pd.DateOffset(years=5)
    return prices[prices.index >= cut]


# ---------------- Data ----------------
tickers = list(SHARES) + list(EXAMPLE_MIX)
prices10 = download(tickers)
last = prices10.iloc[-1]
values = pd.Series({t: SHARES[t] * last[t] for t in SHARES})
amount = float(values.sum())
w = normalize_weights(values.to_dict())
prices5 = last_five_years(prices10)
print(f"Data through {prices10.index[-1].date()}; portfolio value ${amount:,.2f}")
print("Weights:", (w * 100).round(1).to_dict())

# ---------------- Step 2: historical measures (Table 2) ----------------
m = compute_metrics(prices5[list(SHARES)], w, amount)
ex_w = normalize_weights(EXAMPLE_MIX)
ex = compute_metrics(prices5[list(EXAMPLE_MIX)], ex_w, amount)
voo = compute_metrics(prices5[["VOO"]], normalize_weights({"VOO": 1}), amount)
table2 = pd.DataFrame({
    "Rosa": [m["cagr"], m["ann_vol"], m["max_drawdown"], m["var95_pct"], m["cvar95_pct"]],
    "Moderate mix": [ex["cagr"], ex["ann_vol"], ex["max_drawdown"], ex["var95_pct"], ex["cvar95_pct"]],
    "VOO": [voo["cagr"], voo["ann_vol"], voo["max_drawdown"], voo["var95_pct"], voo["cvar95_pct"]],
}, index=["CAGR", "Volatility", "Max drawdown", "VaR 95%", "ES 95%"])
print("\nTable 2\n", (table2 * 100).round(2))
print("Risk contribution:", (m["risk_contribution"] * 100).round(1).to_dict())

# ---------------- Steps 0, 1 and 4 ----------------
print("\nReadiness:", [r["title"] for r in readiness_check(2, 1.5, True, False)])
label, score, band = risk_profile({"horizon": 3, "drop": 1, "goal": 2})
print("Risk profile:", label, score, band)
types = {t: classify(t) for t in w.index}
print("Ideas:", [i["title"] for i in build_suggestions(w, types, label, band, m)])

# ---------------- Step 3: projections (Table 3) and fees ----------------
sims = {}
for name, ret in [("current", m["daily_returns"]), ("moderate", ex["daily_returns"])]:
    s = simulate_paths(ret, amount, PLAN["years"], EXPECTED[name], monthly=PLAN["monthly"],
                       annual_fee=PLAN["fee"], inflation=PLAN["inflation"], goal=PLAN["goal"])
    sims[name] = s
    end = s["bands_real"].iloc[-1]
    print(f"\nTable 3 ({name}): 5th {end['low']:,.0f}  median {end['mid']:,.0f}  95th {end['high']:,.0f}  "
          f"P(below put in) {s['prob_loss']:.1%}  P(goal) {s['prob_goal']:.1%}")
for f in [0.0005, 0.005, 0.01, 0.02]:
    s = simulate_paths(m["daily_returns"], amount, 15, EXPECTED["current"], monthly=600, annual_fee=f, inflation=0.03)
    print(f"Fee {f:.2%}: median {s['bands_real'].iloc[-1]['mid']:,.0f}, lost to fees {s['fee_cost_real']:,.0f}")


# ---------------- Block bootstrap check ----------------
def block_sim(r, years, er, n=2000, seed=42):
    """Same as simulate_paths, but each month is 21 CONSECUTIVE real days (Kunsch, 1989)."""
    rng = np.random.default_rng(seed)
    adj = r - r.mean() + ((1 + er) ** (1 / TRADING_DAYS) - 1)
    v = np.full(n, amount)
    for _ in range(years * 12):
        idx = rng.integers(0, len(adj) - 21, n)[:, None] + np.arange(21)
        v = v * np.prod(1 + adj[idx], axis=1) * (1 - PLAN["fee"]) ** (1 / 12) + PLAN["monthly"]
    real = v / (1 + PLAN["inflation"]) ** years
    invested = amount + PLAN["monthly"] * years * 12
    return np.percentile(real, 5), np.percentile(real, 50), (v < invested).mean()


for name, ret in [("current", m["daily_returns"]), ("moderate", ex["daily_returns"])]:
    lo, mid, pl = block_sim(ret.values, 15, EXPECTED[name])
    print(f"Block bootstrap ({name}): 5th {lo:,.0f}  median {mid:,.0f}  P(below put in) {pl:.1%}")


# ---------------- VaR backtest (Table 4) ----------------
def chi2_sf(x, df):
    return math.erfc(math.sqrt(x / 2)) if df == 1 else math.exp(-x / 2)


def kupiec(x, T, p):
    ph = x / T
    lr = -2 * (((T - x) * math.log(1 - p) + x * math.log(p)) -
               ((T - x) * math.log(1 - ph) + (x * math.log(ph) if x else 0)))
    return lr, chi2_sf(lr, 1)


def christoffersen(hits):
    h = hits.astype(int)
    n = {(a, b): 0 for a in (0, 1) for b in (0, 1)}
    for a, b in zip(h[:-1], h[1:]):
        n[(a, b)] += 1
    p01 = n[(0, 1)] / (n[(0, 0)] + n[(0, 1)])
    p11 = n[(1, 1)] / (n[(1, 0)] + n[(1, 1)]) if (n[(1, 0)] + n[(1, 1)]) else 0
    p = (n[(0, 1)] + n[(1, 1)]) / len(h[1:])

    def ll(q, a, b):
        return (a * math.log(1 - q) if a else 0) + (b * math.log(q) if b and q > 0 else 0)
    lr = -2 * (ll(p, n[(0, 0)] + n[(1, 0)], n[(0, 1)] + n[(1, 1)]) - ll(p01, n[(0, 0)], n[(0, 1)]) - ll(p11, n[(1, 0)], n[(1, 1)]))
    return lr, chi2_sf(lr, 1)


r10 = prices10[list(SHARES)].pct_change().dropna().dot(w.values).values   # today's weights over ten years
T = len(r10) - WINDOW
print(f"\nTable 4: {T} forecasts")
var_hist95 = None
for conf, z in [(0.95, 1.6449), (0.99, 2.3263)]:
    p = 1 - conf
    hist = np.array([-np.percentile(r10[t - WINDOW:t], p * 100) for t in range(WINDOW, len(r10))])
    mu = np.array([r10[t - WINDOW:t].mean() for t in range(WINDOW, len(r10))])
    sd = np.array([r10[t - WINDOW:t].std(ddof=1) for t in range(WINDOW, len(r10))])
    for name, var in [("Historical", hist), ("Normal", -(mu - z * sd))]:
        hits = r10[WINDOW:] < -var
        lr_pof, p_pof = kupiec(int(hits.sum()), T, p)
        lr_ind, p_ind = christoffersen(hits)
        print(f"{name} {conf:.0%}: {hits.sum()} exceedances (expected {T * p:.1f}), Kupiec p={p_pof:.3f}, "
              f"independence p={p_ind:.3f}, conditional coverage p={chi2_sf(lr_pof + lr_ind, 2):.3f}")
        if name == "Historical" and conf == 0.95:
            var_hist95 = var

# ---------------- Figures ----------------
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
usd = mt.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}K")
d5 = m["growth"].index

fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 3.7), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
a1.plot(d5, m["growth"], color=BLUE, label="Current portfolio")
a1.plot(ex["growth"].index, ex["growth"], color=ORANGE, label="Example moderate mix")
a1.yaxis.set_major_formatter(usd); a1.set_title("Panel A. Portfolio value", loc="left", fontsize=9); a1.legend()
a2.plot(m["drawdown"].index, m["drawdown"], color=BLUE); a2.plot(ex["drawdown"].index, ex["drawdown"], color=ORANGE)
a2.yaxis.set_major_formatter(mt.PercentFormatter(1.0)); a2.set_title("Panel B. Drawdown from previous high", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig1_growth_drawdown.png"), dpi=220); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 2.3))
y = np.arange(len(w))
ax.barh(y - 0.19, w.values, 0.36, color=BLUE, label="Share of money")
ax.barh(y + 0.19, m["risk_contribution"].values, 0.36, color=ORANGE, label="Share of risk")
ax.set_yticks(y, w.index); ax.invert_yaxis(); ax.xaxis.set_major_formatter(mt.PercentFormatter(1.0)); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig2_risk_share.png"), dpi=220); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True)
for ax, name in zip(axes, ["current", "moderate"]):
    b = sims[name]["bands_real"]
    ax.fill_between(b.index, b["low"], b["high"], color="#cce3fd")
    ax.plot(b.index, b["mid"], color=BLUE); ax.plot(b.index, sims[name]["invested_path"].values, color=GRAY, ls="--")
    ax.axhline(PLAN["goal"], color=ORANGE); ax.yaxis.set_major_formatter(usd); ax.set_xlabel("Years from today")
    ax.set_title(f"{name.title()} ({EXPECTED[name]:.0%} assumed return)", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig3_projection.png"), dpi=220); plt.close(fig)

dates = prices10.index[1:][WINDOW:]
hits = r10[WINDOW:] < -var_hist95
fig, ax = plt.subplots(figsize=(6.5, 2.5))
ax.plot(dates, r10[WINDOW:], color="#b9c2cf", lw=0.5); ax.plot(dates, -var_hist95, color=BLUE)
ax.scatter(dates[hits], r10[WINDOW:][hits], s=9, color=ORANGE, zorder=3)
ax.yaxis.set_major_formatter(mt.PercentFormatter(1.0))
fig.tight_layout(); fig.savefig(os.path.join(HERE, "fig4_backtest.png"), dpi=220); plt.close(fig)
print("\nFigures saved in", HERE)
