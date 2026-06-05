"""Fetch today's-snapshot fundamentals for the extended Nifty 100 universe."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import NIFTY_100_EXTENDED_UNIVERSE
from market_data.fundamentals import coverage_summary, fetch_snapshot, save_snapshot


def main() -> None:
    tickers = NIFTY_100_EXTENDED_UNIVERSE
    print(f"Fetching fundamentals snapshot for {len(tickers)} tickers...\n")
    df = fetch_snapshot(tickers)
    print(f"\nGot data for {len(df)} of {len(tickers)} tickers\n")

    print("Coverage by field:")
    print(coverage_summary(df).to_string(index=False))
    print()

    print("Sample ratios for first 10 tickers:")
    cols = ["symbol", "trailingPE", "priceToBook", "returnOnEquity",
            "debtToEquity", "operatingMargins", "earnings_yield"]
    print(df[cols].head(10).round(3).to_string(index=False))
    print()

    path = save_snapshot(df)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
