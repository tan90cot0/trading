"""Parse all cached XBRL files -> single parquet of canonical fundamentals.

Reads every file in `data/raw/xbrl/` (downloaded by download_xbrl_files.py),
parses it, and writes one row per filing to `parsed_fundamentals.parquet`.

Output columns:
  symbol, period_start, period_end, filing_date, consolidated, audited,
  revenue, net_income, eps, equity, total_debt, total_assets, net_margin
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import DATA_PROCESSED, DATA_RAW
from market_data.xbrl_parser import parse_quarterly_filing
from scripts.download_xbrl_files import cache_path_for

CACHE_DIR = DATA_RAW / "xbrl"


def main() -> None:
    filings = pd.read_parquet(DATA_PROCESSED / "nse_filings_index.parquet")
    new_format = filings[
        filings["format_version"].eq("New") & filings["xbrl_url"].notna()
    ].copy().reset_index(drop=True)

    print(f"Parsing {len(new_format)} XBRL filings from cache...")

    rows: list[dict] = []
    missing = 0
    errors = 0
    for i, row in new_format.iterrows():
        path = cache_path_for(row["xbrl_url"])
        if not path.exists():
            missing += 1
            continue
        try:
            xml = path.read_bytes()
            facts = parse_quarterly_filing(
                xml_bytes=xml,
                period_start=row["period_start"],
                period_end=row["period_end"],
                consolidated=bool(row["consolidated"]),
            )
            rows.append({
                "symbol": row["symbol"],
                "period_start": row["period_start"],
                "period_end": row["period_end"],
                "filing_date": row["filing_date"],
                "consolidated": bool(row["consolidated"]),
                "audited": bool(row["audited"]),
                "revenue": facts["_revenue"],
                "net_income": facts["_net_income"],
                "eps": facts["_eps"],
                "equity": facts["_equity"],
                "total_debt": facts["_total_debt"],
                "total_assets": facts["_total_assets"],
                "net_margin": facts["_net_margin"],
                "expenses": facts["_expenses"],
            })
        except Exception as e:
            errors += 1
            if errors <= 10:
                print(f"  ERROR parsing {row['symbol']} {row['period_end'].date()}: "
                      f"{type(e).__name__}: {e}")

        if (i + 1) % 500 == 0:
            print(f"  parsed {i+1}/{len(new_format)}")

    df = pd.DataFrame(rows)
    print()
    print(f"Parsed: {len(df):,}  (missing files: {missing}, errors: {errors})")
    print()
    print("Coverage of canonical fields:")
    for col in ["revenue", "net_income", "eps", "equity", "total_debt", "total_assets"]:
        non_null = df[col].notna().sum()
        print(f"  {col:13} {non_null:>5,} / {len(df):,} ({100*non_null/len(df):.1f}%)")

    out = DATA_PROCESSED / "parsed_fundamentals.parquet"
    df.to_parquet(out, index=False)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
