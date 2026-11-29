"""Download daily prices once, save them in data/, reuse them afterwards.
(Copied from Quant-Researcher-3, commit 20ef68c: get_prices and validate_prices only.)"""
from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).parent / "data"


def get_prices(tickers, start="1990-01-01"):
    """Return a table of adjusted closing prices: one row per day, one column per ticker.

    The first time you ask for a ticker it is downloaded and saved to data/<TICKER>.csv.
    Next time the saved file is used (fast, works offline).
    To refresh to today's prices, delete the csv files in data/.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    DATA_DIR.mkdir(exist_ok=True)
    columns = {}
    for t in tickers:
        file = DATA_DIR / f"{t}.csv"
        if not file.exists():
            print(f"downloading {t} ...")
            df = yf.download(t, start=start, auto_adjust=True, progress=False)
            if df.empty:
                print(f"  WARNING: no data for {t}, skipping")
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.to_csv(file)
        columns[t] = pd.read_csv(file, index_col=0, parse_dates=True)["Close"]
    return pd.DataFrame(columns).sort_index()


def validate_prices(prices, max_daily_move=0.4, stale_days=10):
    """Basic data-quality checks. Bad data silently ruins backtests, so we look before we trust.

    Prints a warning for: price <= 0, a one-day move bigger than +-40% (often a data error or
    an unadjusted split), a price frozen for 10+ days, and very short histories.
    Returns the list of warnings (empty = clean).
    """
    warnings = []
    for t in prices.columns:
        p = prices[t].dropna()
        if p.empty:
            warnings.append(f"{t}: no data"); continue
        if (p <= 0).any():
            warnings.append(f"{t}: non-positive prices")
        big = p.pct_change().abs() > max_daily_move
        if big.any():
            warnings.append(f"{t}: {int(big.sum())} daily moves above {max_daily_move:.0%} (first: {big.idxmax().date()})")
        frozen = (p.diff() == 0).astype(int).groupby((p.diff() != 0).cumsum()).cumsum().max()
        if frozen >= stale_days:
            warnings.append(f"{t}: price unchanged for {int(frozen)} days in a row")
        if len(p) < 252:
            warnings.append(f"{t}: only {len(p)} days of history")
    for w in warnings:
        print("  DATA WARNING:", w)
    return warnings
