"""Fetch the extended (less survivorship-biased) stock universe.

Same flow as fetch_stocks.py but for NIFTY_100_EXTENDED_UNIVERSE, which adds
~25 historically prominent names that are no longer in the Nifty 100.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DEFAULT_START, NIFTY_100_EXTENDED_UNIVERSE
from market_data.fetch import clean_outliers, fetch_universe, save, validate


def main() -> None:
    tickers = NIFTY_100_EXTENDED_UNIVERSE
    print(f"Fetching {len(tickers)} tickers from {DEFAULT_START} to today...")
    df = fetch_universe(tickers=tickers, start=DEFAULT_START)

    warnings = validate(df, tickers)
    for w in warnings:
        print(f"  WARN: {w}")

    df = df.dropna(subset=["close"]).reset_index(drop=True)
    df, n_patched = clean_outliers(df)
    if n_patched:
        print(f"Patched {n_patched} outlier bars total.\n")

    raw_path, processed_path = save(df, name="stocks_extended_daily")

    print()
    print(f"Rows: {len(df):,}")
    print(f"Symbols with data: {df['symbol'].nunique()}")
    print(f"Date range: {df['timestamp'].min().date()} -> {df['timestamp'].max().date()}")

    coverage = (
        df.groupby("symbol")
        .agg(rows=("timestamp", "size"),
             first=("timestamp", "min"))
        .sort_values("rows", ascending=True)
    )
    short_history = coverage[coverage["rows"] < 1500]
    if not short_history.empty:
        print()
        print("Symbols with < 1500 trading days (newer listings or partial history):")
        print(short_history.to_string())
    print()
    print(f"Saved processed: {processed_path}")


if __name__ == "__main__":
    main()
