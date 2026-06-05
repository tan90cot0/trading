"""Historical OHLCV fetcher (yfinance -> long-format parquet).

Long format chosen deliberately: one row per (timestamp, symbol). This is what
the backtest engine consumes and what a time-series DB would store. Wide
formats look nice in pandas but are awkward for everything else.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

from config import DATA_PROCESSED, DATA_RAW

REQUIRED_COLS = ["open", "high", "low", "close", "volume"]

# Indian equity circuit breakers cap moves at 20% in a day, so anything
# materially above that is a data error (typically a partial split adjustment
# from yfinance). 30% gives a comfortable safety margin.
OUTLIER_RETURN_THRESHOLD = 0.30


def _fetch_one(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Single-ticker fetch via Ticker.history (more reliable than bulk download)."""
    t = yf.Ticker(ticker)
    raw = t.history(
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        repair=True,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    raw = raw.reset_index().rename(columns={"Date": "timestamp"})
    raw["symbol"] = ticker
    raw.columns = [c.lower() if isinstance(c, str) else c for c in raw.columns]
    if "adj close" in raw.columns:
        raw = raw.drop(columns=["adj close"])
    return raw[["timestamp", "symbol", *REQUIRED_COLS]]


def fetch_universe(
    tickers: list[str],
    start: str,
    end: str | None = None,
    progress: bool = True,
) -> pd.DataFrame:
    """Fetch daily OHLCV for tickers. Returns long-format DataFrame.

    Columns: timestamp, symbol, open, high, low, close, volume.
    Prices are split/dividend-adjusted (auto_adjust=True).

    Uses per-ticker yf.Ticker.history(). Bulk yf.download() has been observed
    to produce systematically corrupted data for some Indian tickers when the
    universe is large (probably a cache/threading interaction).
    """
    if end is None:
        end = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    frames: list[pd.DataFrame] = []
    failed: list[str] = []
    for i, ticker in enumerate(tickers, start=1):
        try:
            df = _fetch_one(ticker, start, end)
        except Exception as e:
            print(f"  [{i}/{len(tickers)}] {ticker}: ERROR {type(e).__name__}: {e}")
            failed.append(ticker)
            continue
        if df.empty:
            failed.append(ticker)
            if progress:
                print(f"  [{i}/{len(tickers)}] {ticker}: no data")
            continue
        frames.append(df)
        if progress and (i % 10 == 0 or i == len(tickers)):
            print(f"  [{i}/{len(tickers)}] fetched {ticker} ({len(df)} rows)")

    if not frames:
        raise RuntimeError(f"yfinance returned no data for any of {tickers}")

    if failed:
        print(f"\n  Failed tickers: {failed}\n")

    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.tz_localize(None)
    return out.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def clean_outliers(
    df: pd.DataFrame,
    threshold: float = OUTLIER_RETURN_THRESHOLD,
    max_gap: int = 5,
    recovery_tolerance: float = 0.10,
) -> tuple[pd.DataFrame, int]:
    """Patch split-induced "V-shape" data errors only.

    Pattern: close drops by >threshold on day i, then within max_gap days
    rebounds by a similar magnitude in the opposite direction, ending close
    (within recovery_tolerance) to the pre-drop level. This is the signature
    of a partial-adjustment data error. A genuine drop or jump (no recovery)
    is left alone — those are real market moves.
    """
    out = []
    n_patched_total = 0
    for sym, g in df.groupby("symbol"):
        g = g.sort_values("timestamp").reset_index(drop=True).copy()
        closes = g["close"].to_numpy().copy()
        n_patched = 0
        i = 1
        while i < len(g):
            prev = closes[i - 1]
            if prev <= 0:
                i += 1
                continue
            ret = closes[i] / prev - 1.0
            if abs(ret) > threshold:
                for j in range(i + 1, min(i + max_gap + 1, len(g))):
                    if closes[j - 1] <= 0:
                        continue
                    recovery_ret = closes[j] / closes[j - 1] - 1.0
                    # opposite-direction move of similar magnitude...
                    if abs(recovery_ret) > threshold and recovery_ret * ret < 0:
                        # ...and lands back near the pre-drop level
                        if abs(closes[j] / prev - 1.0) < recovery_tolerance:
                            for k in range(i, j):
                                g.loc[k, ["open", "high", "low", "close"]] = prev
                                closes[k] = prev
                                n_patched += 1
                            break
            i += 1
        if n_patched:
            print(f"  cleaned {n_patched} outlier bars in {sym}")
        n_patched_total += n_patched
        out.append(g)
    return pd.concat(out, ignore_index=True), n_patched_total


def validate(df: pd.DataFrame, tickers: list[str]) -> list[str]:
    """Return a list of validation warnings. Empty = clean."""
    warnings: list[str] = []

    missing_tickers = set(tickers) - set(df["symbol"].unique())
    if missing_tickers:
        warnings.append(f"no data returned for: {sorted(missing_tickers)}")

    # Drop rows where every OHLC is NaN (yfinance pads non-trading days for some tickers).
    all_nan = df[REQUIRED_COLS].isna().all(axis=1)
    if all_nan.any():
        warnings.append(f"{all_nan.sum()} all-NaN rows present (will be dropped)")

    clean = df.loc[~all_nan]
    for sym, g in clean.groupby("symbol"):
        if (g[["open", "high", "low", "close"]] <= 0).any().any():
            warnings.append(f"{sym}: non-positive prices found")
        if g["timestamp"].duplicated().any():
            warnings.append(f"{sym}: duplicate timestamps found")

    return warnings


def save(df: pd.DataFrame, name: str) -> tuple[Path, Path]:
    """Save raw (timestamped) and processed (canonical) parquet files."""
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_path = DATA_RAW / f"{name}_{stamp}.parquet"
    processed_path = DATA_PROCESSED / f"{name}.parquet"

    df.to_parquet(raw_path, index=False)
    df.to_parquet(processed_path, index=False)
    return raw_path, processed_path


def load(name: str) -> pd.DataFrame:
    """Load a previously saved processed dataset."""
    path = DATA_PROCESSED / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/fetch_data.py first.")
    return pd.read_parquet(path)
