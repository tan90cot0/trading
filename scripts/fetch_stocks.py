"""Fetch the Nifty-100-ish stock universe -> data/processed/stocks_daily.parquet.

This is the same flow as fetch_data.py for ETFs, but pulls ~85 stocks. With
threads=False (needed for yfinance cache stability), expect ~2-3 minutes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DEFAULT_START, NIFTY_100_UNIVERSE
from market_data.fetch import clean_outliers, fetch_universe, save, validate


def main() -> None:
    print(f"Fetching {len(NIFTY_100_UNIVERSE)} tickers from {DEFAULT_START} to today...")
    print("(this can take a few minutes — yfinance is rate-limited and we run single-threaded)")
    df = fetch_universe(tickers=NIFTY_100_UNIVERSE, start=DEFAULT_START)

    warnings = validate(df, NIFTY_100_UNIVERSE)
    for w in warnings:
        print(f"  WARN: {w}")

    df = df.dropna(subset=["close"]).reset_index(drop=True)

    df, n_patched = clean_outliers(df)
    if n_patched:
        print(f"Patched {n_patched} outlier bars total.\n")

    raw_path, processed_path = save(df, name="stocks_daily")

    print()
    print(f"Rows: {len(df):,}")
    print(f"Symbols with data: {df['symbol'].nunique()}")
    print(f"Date range: {df['timestamp'].min().date()} -> {df['timestamp'].max().date()}")
    print()

    coverage = (
        df.groupby("symbol")
        .agg(rows=("timestamp", "size"),
             first=("timestamp", "min"),
             last=("timestamp", "max"))
        .sort_values("rows", ascending=True)
    )
    too_short = coverage[coverage["rows"] < 1500]
    if not too_short.empty:
        print(f"Symbols with < 1500 trading days of history "
              f"(will be effectively excluded for older strategies):")
        print(too_short.to_string())
        print()
    print(f"Saved processed: {processed_path}")


if __name__ == "__main__":
    main()
