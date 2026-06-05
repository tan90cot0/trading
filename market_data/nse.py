"""NSE (National Stock Exchange of India) data access.

The NSE corporate-filings API returns financial-results filings for a given
ticker over a date range. It needs:
  1. A session warmed up with cookies from the main NSE site.
  2. Browser-like headers (User-Agent + Referer).
  3. Brotli decoding (responses are br-compressed).

The API returns one row per filing with the URL of the XBRL document and
crucially the `filingDate` — the date the filing became public. THIS is
what we use for point-in-time backtesting: a strategy on date T only sees
filings with broadcastDate <= T.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import pandas as pd
import requests

NSE_HOST = "https://www.nseindia.com"
FILINGS_API = NSE_HOST + "/api/corporates-financial-results"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer": NSE_HOST + "/companies-listing/corporate-filings-financial-results",
}

logger = logging.getLogger(__name__)


@dataclass
class Filing:
    symbol: str
    period_end: pd.Timestamp        # quarter end (toDate)
    period_start: pd.Timestamp      # quarter start (fromDate)
    filing_date: pd.Timestamp       # broadcast date (point-in-time)
    consolidated: bool
    format_version: str             # "New" (XBRL) or "Old" (HTML only)
    audited: bool
    xbrl_url: str | None
    html_url: str | None
    isin: str
    relating_to: str                # "Second Quarter" etc.
    fy: str                         # "01-Apr-2023 To 31-Mar-2024"
    seq_number: str

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "period_end": self.period_end,
            "period_start": self.period_start,
            "filing_date": self.filing_date,
            "consolidated": self.consolidated,
            "format_version": self.format_version,
            "audited": self.audited,
            "xbrl_url": self.xbrl_url,
            "html_url": self.html_url,
            "isin": self.isin,
            "relating_to": self.relating_to,
            "fy": self.fy,
            "seq_number": self.seq_number,
        }


def _parse_nse_datetime(s: str | None) -> pd.Timestamp | None:
    """NSE uses '27-Oct-2023 20:26' for filing/broadcast and '01-Jul-2023' for periods."""
    if not s or s == "-":
        return None
    for fmt in ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M", "%d-%b-%Y"):
        try:
            return pd.Timestamp(datetime.strptime(s, fmt))
        except ValueError:
            continue
    return None


def make_session() -> requests.Session:
    """Establish an NSE session by warming up cookies."""
    s = requests.Session()
    s.headers.update(DEFAULT_HEADERS)
    # Two-step warmup: home, then the filings page (which sets the cookies the API checks).
    s.get(NSE_HOST, timeout=15)
    s.get(NSE_HOST + "/companies-listing/corporate-filings-financial-results", timeout=15)
    return s


def _to_nse_symbol(yf_symbol: str) -> str:
    """Strip ' .NS' / '.BO' / etc. yf suffixes."""
    return yf_symbol.split(".", 1)[0]


def fetch_filings_index_for_symbol(
    session: requests.Session,
    symbol: str,
    start_date: str = "2015-01-01",
    end_date: str | None = None,
    retries: int = 3,
    retry_backoff: float = 4.0,
) -> list[Filing]:
    """Fetch all financial-results filings for `symbol` over the date range.

    Dates are interpreted as DD-MM-YYYY by NSE.
    """
    nse_sym = _to_nse_symbol(symbol)
    if end_date is None:
        end_date = datetime.utcnow().strftime("%Y-%m-%d")

    # Convert YYYY-MM-DD -> DD-MM-YYYY for NSE
    def _fmt(d: str) -> str:
        return datetime.strptime(d, "%Y-%m-%d").strftime("%d-%m-%Y")

    params = {
        "index": "equities",
        "period": "Quarterly",
        "from_date": _fmt(start_date),
        "to_date": _fmt(end_date),
        "symbol": nse_sym,
    }

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = session.get(FILINGS_API, params=params, timeout=30)
            if r.status_code == 401:
                # Cookie expired; re-warm and retry without consuming a retry attempt.
                session = make_session()
                continue
            r.raise_for_status()
            data = r.json()
            break
        except (requests.RequestException, ValueError) as e:
            last_err = e
            time.sleep(retry_backoff * (attempt + 1))
    else:
        logger.warning(f"NSE filings fetch failed for {symbol}: {last_err}")
        return []

    out: list[Filing] = []
    for e in data:
        period_end = _parse_nse_datetime(e.get("toDate"))
        period_start = _parse_nse_datetime(e.get("fromDate"))
        filing_dt = _parse_nse_datetime(e.get("broadCastDate")) or _parse_nse_datetime(e.get("filingDate"))
        if period_end is None or filing_dt is None:
            continue

        xbrl = e.get("xbrl") or ""
        if xbrl.endswith("/-") or xbrl.endswith("/-/"):
            xbrl_url = None
        else:
            xbrl_url = xbrl or None

        out.append(Filing(
            symbol=symbol,
            period_end=period_end,
            period_start=period_start if period_start else period_end - pd.Timedelta(days=90),
            filing_date=filing_dt,
            consolidated=(e.get("consolidated") == "Consolidated"),
            format_version=e.get("format") or "Unknown",
            audited=(e.get("audited") == "Audited"),
            xbrl_url=xbrl_url,
            html_url=e.get("resultDetailedDataLink"),
            isin=e.get("isin") or "",
            relating_to=e.get("relatingTo") or "",
            fy=e.get("financialYear") or "",
            seq_number=e.get("seqNumber") or "",
        ))
    return out


def fetch_filings_index(
    tickers: Iterable[str],
    start_date: str = "2015-01-01",
    end_date: str | None = None,
    request_interval: float = 1.0,
    progress: bool = True,
) -> pd.DataFrame:
    """Bulk-fetch filings index for many tickers. Rate-limited to 1 req/sec by default."""
    session = make_session()
    rows: list[dict] = []
    failed: list[str] = []

    tickers_list = list(tickers)
    for i, tk in enumerate(tickers_list, start=1):
        try:
            filings = fetch_filings_index_for_symbol(session, tk, start_date, end_date)
            if not filings:
                failed.append(tk)
            for f in filings:
                rows.append(f.to_dict())
            if progress and (i % 10 == 0 or i == len(tickers_list)):
                print(f"  [{i}/{len(tickers_list)}] {tk}: {len(filings)} filings  "
                      f"(running total: {len(rows)})")
        except Exception as e:
            failed.append(tk)
            print(f"  [{i}/{len(tickers_list)}] {tk}: EXCEPTION {type(e).__name__}: {e}")
        time.sleep(request_interval)

    if failed:
        print(f"\n  Failed/empty for {len(failed)} tickers: {failed[:15]}{'...' if len(failed)>15 else ''}")

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["symbol", "period_end", "filing_date"]).reset_index(drop=True)
