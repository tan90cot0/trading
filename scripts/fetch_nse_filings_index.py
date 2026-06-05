"""Build the index of all NSE quarterly-results filings for our universe.

This is Day 1 of the point-in-time fundamentals pipeline. We just want a
DataFrame of (symbol, period_end, filing_date, xbrl_url, ...) — no parsing
yet, no financial data yet. That comes Day 2-3.

Each ticker takes ~1 second (rate-limited). ~120 tickers = ~2 minutes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_PROCESSED, NIFTY_100_EXTENDED_UNIVERSE
from market_data.nse import fetch_filings_index


def main() -> None:
    tickers = NIFTY_100_EXTENDED_UNIVERSE
    print(f"Fetching NSE filings index for {len(tickers)} tickers (2015-01-01 → today)...\n")

    df = fetch_filings_index(tickers, start_date="2015-01-01")

    if df.empty:
        print("\nNo filings retrieved. Likely NSE is blocking us.")
        return

    print(f"\nTotal filings: {len(df):,}")
    print(f"Unique symbols: {df['symbol'].nunique()}")
    print(f"Period range: {df['period_end'].min().date()} → {df['period_end'].max().date()}")
    print()

    print("Format split (Old = HTML only, New = XBRL):")
    print(df["format_version"].value_counts().to_string())
    print()

    print("Consolidated vs standalone:")
    print(df["consolidated"].value_counts().rename({True: "Consolidated", False: "Standalone"}).to_string())
    print()

    print("Filings-per-symbol distribution:")
    counts = df.groupby("symbol").size().sort_values()
    print(f"  min: {counts.min()}, median: {counts.median():.0f}, max: {counts.max()}")
    print()
    if counts.min() < 20:
        thin = counts[counts < 20]
        print(f"Symbols with < 20 filings ({len(thin)}):")
        print(thin.to_string())
        print()

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = DATA_PROCESSED / "nse_filings_index.parquet"
    df.to_parquet(out, index=False)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
