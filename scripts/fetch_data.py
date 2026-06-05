"""Fetch the ETF universe and save to data/processed/etf_daily.parquet."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DEFAULT_START, ETF_UNIVERSE
from market_data.fetch import clean_outliers, fetch_universe, save, validate


def main() -> None:
    print(f"Fetching {len(ETF_UNIVERSE)} tickers from {DEFAULT_START} to today...")
    df = fetch_universe(tickers=ETF_UNIVERSE, start=DEFAULT_START)

    warnings = validate(df, ETF_UNIVERSE)
    for w in warnings:
        print(f"  WARN: {w}")

    df = df.dropna(subset=["close"]).reset_index(drop=True)

    df, n_patched = clean_outliers(df)
    if n_patched:
        print(f"Patched {n_patched} outlier bars total.\n")

    raw_path, processed_path = save(df, name="etf_daily")

    print()
    print(f"Rows: {len(df):,}")
    print(f"Date range: {df['timestamp'].min().date()} -> {df['timestamp'].max().date()}")
    print()
    print("Per-symbol coverage:")
    summary = (
        df.groupby("symbol")
        .agg(rows=("timestamp", "size"),
             first=("timestamp", "min"),
             last=("timestamp", "max"))
        .sort_values("rows", ascending=False)
    )
    print(summary.to_string())
    print()
    print(f"Saved raw:       {raw_path}")
    print(f"Saved processed: {processed_path}")


if __name__ == "__main__":
    main()
