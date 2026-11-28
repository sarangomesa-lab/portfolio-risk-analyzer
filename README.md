# Portfolio Risk Explorer

A free web dashboard that explains portfolio risk in plain language for Small Business Development Center (SBDC) clients. It uses live prices from Yahoo Finance.

**Live app:** https://portfolio-risk-analyzer-kexqx8wnjc4agchbvsj8jb.streamlit.app

Built for an independent study in the M.S. in Quantitative Finance and Economics, Texas State University (Susana Arango; faculty advisor: Dr. Yao-Yu Chih).

## What the tool does

| Step | What it shows |
| --- | --- |
| 0. Ready to invest? | Emergency fund, business cash, high-interest debt, timing; the business as a share of total wealth |
| 1. Risk style | A three-question risk profile and whether the portfolio's swings fit it |
| 2. Your portfolio | Return, volatility, maximum drawdown, 95% VaR, Expected Shortfall, risk contribution, correlations |
| 3. What could happen | Bootstrap simulation with monthly deposits, fees and inflation; chance of loss and of reaching a goal |
| 4. Ideas to consider | Diversification checks based on SEC and FINRA guidance; comparison with an example mix |
| 5. Your summary | A printable report |

## Files

| File | Purpose |
| --- | --- |
| `app.py` | The dashboard screens (Streamlit) |
| `risk_engine.py` | All calculations, with a plain-English note on each step |
| `requirements.txt` | Python packages |
| `.streamlit/config.toml` | Colors and fonts |
| `paper/reproduce_paper.py` | Recreates every number, table and figure in the paper |

## Reproduce the paper's results

```
pip install -r requirements.txt matplotlib
python paper/reproduce_paper.py
```

The script downloads ten years of prices ending November 27, 2026, runs the case study, the 15-year projections, the VaR backtest (Kupiec and Christoffersen tests) and the block-bootstrap check, prints the results, and saves the four figures in `paper/`. Yahoo Finance revises adjusted prices when dividends are paid, so a later download can differ slightly in the last decimals.

## Run the app on your own computer

```
pip install -r requirements.txt
streamlit run app.py
```

## Disclaimer

Educational use only. This tool is not investment advice. Past results do not guarantee future results.
