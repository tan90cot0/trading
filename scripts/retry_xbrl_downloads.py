"""Slow, single-threaded retry of XBRL downloads that previously failed.

NSE rate-limited the parallel download. Run this script after waiting some
hours; it goes one request at a time with 2-second sleeps, which they
tolerate. Resumable (skips already-cached files).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import DATA_PROCESSED
from market_data.nse import make_session
from scripts.download_xbrl_files import cache_path_for

REQUEST_INTERVAL = 2.0
MAX_RETRIES = 3


def main() -> None:
    fail_log = DATA_PROCESSED / "xbrl_download_failures.txt"
    if not fail_log.exists():
        print("No failure log found; nothing to retry.")
        return

    failed_urls: list[str] = []
    for line in fail_log.read_text().splitlines():
        url = line.split("\t", 1)[0].strip()
        if url and not cache_path_for(url).exists():
            failed_urls.append(url)
    print(f"{len(failed_urls)} URLs to retry (cached ones already filtered out).")
    if not failed_urls:
        return

    session = make_session()
    fetched = 0
    still_failed: list[tuple[str, str]] = []
    for i, url in enumerate(failed_urls, start=1):
        ok = False
        last_err = None
        for attempt in range(MAX_RETRIES):
            try:
                r = session.get(url, timeout=30)
                if r.status_code == 401:
                    session = make_session()
                    continue
                r.raise_for_status()
                cache_path_for(url).write_bytes(r.content)
                ok = True
                break
            except Exception as e:
                last_err = e
                time.sleep(5 * (attempt + 1))
        if ok:
            fetched += 1
        else:
            still_failed.append((url, f"{type(last_err).__name__}: {last_err}"))
        if i % 50 == 0:
            print(f"  retry {i}/{len(failed_urls)}: ok={fetched} fail={len(still_failed)}")
        time.sleep(REQUEST_INTERVAL)

    print(f"\nDone. Fetched: {fetched}, still failed: {len(still_failed)}")
    if still_failed:
        fail_log.write_text("\n".join(f"{u}\t{e}" for u, e in still_failed))


if __name__ == "__main__":
    main()
