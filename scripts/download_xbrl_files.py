"""Download all XBRL filings to local cache. Resumable.

XBRL files are tiny (~50-100 KB). Total ~5,900 files = ~400 MB. Parallel
downloads from nsearchives.nseindia.com (archives CDN — tolerates more
concurrency than the NSE API). Resumable: skips files already cached.
"""
from __future__ import annotations

import hashlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import DATA_RAW, DATA_PROCESSED
from market_data.nse import make_session

CACHE_DIR = DATA_RAW / "xbrl"
MAX_WORKERS = 8
MAX_RETRIES = 3
_session_lock = threading.Lock()
_thread_local = threading.local()


def cache_path_for(url: str) -> Path:
    """Deterministic local filename: hash(url) + .xml so duplicates collapse."""
    h = hashlib.sha1(url.encode()).hexdigest()[:16]
    return CACHE_DIR / f"{h}.xml"


def _get_session():
    s = getattr(_thread_local, "session", None)
    if s is None:
        with _session_lock:
            s = make_session()
        _thread_local.session = s
    return s


def _fetch_one(url: str) -> tuple[str, bool, str | None]:
    path = cache_path_for(url)
    if path.exists():
        return url, True, None
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            sess = _get_session()
            r = sess.get(url, timeout=30)
            if r.status_code == 401:
                _thread_local.session = make_session()
                continue
            r.raise_for_status()
            path.write_bytes(r.content)
            return url, True, None
        except Exception as e:
            last_err = e
    return url, False, f"{type(last_err).__name__}: {last_err}"


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    filings = pd.read_parquet(DATA_PROCESSED / "nse_filings_index.parquet")
    new_format = filings[
        filings["format_version"].eq("New") & filings["xbrl_url"].notna()
    ].copy()
    urls = new_format["xbrl_url"].drop_duplicates().tolist()
    print(f"{len(urls)} unique XBRL URLs to fetch")

    todo_urls = [u for u in urls if not cache_path_for(u).exists()]
    already = len(urls) - len(todo_urls)
    print(f"Already cached: {already}    To fetch: {len(todo_urls)}    Workers: {MAX_WORKERS}\n")

    if not todo_urls:
        return

    fetched = 0
    failed: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = {ex.submit(_fetch_one, u): u for u in todo_urls}
        done = 0
        for fut in as_completed(futures):
            url, ok, err = fut.result()
            done += 1
            if ok:
                fetched += 1
            else:
                failed.append((url, err or "unknown"))
            if done % 100 == 0:
                print(f"  done {done}/{len(todo_urls)}  ok={fetched}  failed={len(failed)}")

    print()
    print(f"Final: fetched {fetched}, failed {len(failed)}")
    if failed:
        fail_log = DATA_PROCESSED / "xbrl_download_failures.txt"
        fail_log.write_text("\n".join(f"{u}\t{e}" for u, e in failed))
        print(f"Failure list: {fail_log}")


if __name__ == "__main__":
    main()
