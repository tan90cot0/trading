"""Live-ish data feed.

We use yfinance to fetch today's bar for our universe and append it to the
cached historical parquet. Indian market close is 15:30 IST; yfinance reflects
the closing print within ~30 minutes of close.

For paper trading at monthly cadence, end-of-day data is sufficient. We don't
need intraday ticks.
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta

import pandas as pd
import yfinance as yf

from market_data.fetch import REQUIRED_COLS


def fetch_latest_bars(tickers: list[str], lookback_days: int = 5) -> pd.DataFrame:
    """Fetch the most recent N days of daily bars for each ticker.

    Returns long-format DataFrame matching the schema of stocks_extended_daily.parquet.
    Tickers that fail are silently dropped (validated by caller via universe-size check).
    """
    end = datetime.now(timezone.utc).date() + timedelta(days=1)
    start = end - timedelta(days=max(lookback_days + 5, 10))  # buffer for weekends

    frames: list[pd.DataFrame] = []
    for tk in tickers:
        try:
            t = yf.Ticker(tk)
            raw = t.history(
                start=start.isoformat(),
                end=end.isoformat(),
                interval="1d",
                auto_adjust=True,
                repair=True,
            )
            if raw is None or raw.empty:
                continue
            raw = raw.reset_index().rename(columns={"Date": "timestamp"})
            raw["symbol"] = tk
            raw.columns = [c.lower() if isinstance(c, str) else c for c in raw.columns]
            if "adj close" in raw.columns:
                raw = raw.drop(columns=["adj close"])
            frames.append(raw[["timestamp", "symbol", *REQUIRED_COLS]])
        except Exception as e:
            print(f"  WARN: fetch_latest failed for {tk}: {type(e).__name__}: {e}")
            continue

    if not frames:
        return pd.DataFrame(columns=["timestamp", "symbol", *REQUIRED_COLS])

    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def assemble_history(cached_history: pd.DataFrame, latest: pd.DataFrame) -> pd.DataFrame:
    """Merge cached history with freshly-fetched bars. Latest bar wins on duplicates."""
    cached_cutoff = cached_history["timestamp"].max()
    new_only = latest[latest["timestamp"] > cached_cutoff]
    if new_only.empty:
        return cached_history
    out = pd.concat([cached_history, new_only], ignore_index=True)
    return out.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
