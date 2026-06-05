"""Fetch fundamental snapshot data from yfinance.

LIMITATION (read carefully):
  yfinance only provides ~5-7 quarters of historical financial statements,
  which is NOT enough for a proper 10-year point-in-time backtest. We instead
  pull TODAY'S snapshot of ratios (P/E, ROE, D/E, etc.) and use them as a
  static cross-sectional factor.

  This introduces SURVIVORSHIP BIAS and LOOKAHEAD BIAS:
    - Today's ROE wasn't known 5 years ago. A stock with today's ROE=25% may
      have had ROE=5% in 2018. Treating it as "quality in 2018" is wrong.
    - Stocks that delisted are gone. Today's snapshot is by definition the
      survivors' snapshot.

  The pragmatic value: this lets us CHEAPLY check whether quality/value
  factors have any directional benefit at all on top of momentum. If yes,
  we invest in proper historical fundamental data. If no, we save the effort.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from config import DATA_PROCESSED

# Fields we extract from yfinance's .info dict. These names are stable across
# yfinance versions; values may be None for some tickers (esp. banks for D/E).
RATIO_FIELDS = [
    "trailingPE",
    "priceToBook",
    "returnOnEquity",
    "returnOnAssets",
    "debtToEquity",
    "profitMargins",
    "operatingMargins",
    "grossMargins",
    "earningsGrowth",
    "revenueGrowth",
    "forwardPE",
    "marketCap",
    "enterpriseToEbitda",
]


def fetch_snapshot(tickers: list[str], progress: bool = True) -> pd.DataFrame:
    """Pull today's-snapshot fundamental ratios for each ticker."""
    rows: list[dict] = []
    failed: list[str] = []
    for i, tk in enumerate(tickers, start=1):
        try:
            info = yf.Ticker(tk).info
        except Exception as e:
            failed.append(tk)
            if progress:
                print(f"  [{i}/{len(tickers)}] {tk}: ERROR {type(e).__name__}: {e}")
            continue
        if not info or "symbol" not in info:
            failed.append(tk)
            if progress:
                print(f"  [{i}/{len(tickers)}] {tk}: no info returned")
            continue
        row = {"symbol": tk}
        for f in RATIO_FIELDS:
            row[f] = info.get(f)
        rows.append(row)
        if progress and (i % 15 == 0 or i == len(tickers)):
            print(f"  [{i}/{len(tickers)}] {tk}")

    if failed:
        print(f"\n  Failed: {failed}\n")

    df = pd.DataFrame(rows)
    df["earnings_yield"] = df["trailingPE"].apply(
        lambda x: 1.0 / x if x and x > 0 else None
    )
    df["book_yield"] = df["priceToBook"].apply(
        lambda x: 1.0 / x if x and x > 0 else None
    )
    df["ebitda_yield"] = df["enterpriseToEbitda"].apply(
        lambda x: 1.0 / x if x and x > 0 else None
    )
    return df


def save_snapshot(df: pd.DataFrame, name: str = "fundamentals_snapshot") -> Path:
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    path = DATA_PROCESSED / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


def load_snapshot(name: str = "fundamentals_snapshot") -> pd.DataFrame:
    path = DATA_PROCESSED / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/fetch_fundamentals.py.")
    return pd.read_parquet(path)


def coverage_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-field % of tickers with a non-null value."""
    n = len(df)
    rows = []
    for f in RATIO_FIELDS + ["earnings_yield", "book_yield", "ebitda_yield"]:
        if f not in df.columns:
            continue
        non_null = df[f].notna().sum()
        rows.append({"field": f, "non_null": non_null, "pct": round(100 * non_null / n, 1)})
    return pd.DataFrame(rows).sort_values("pct", ascending=False)
