"""Point-in-time fundamentals: 'what was known on date T?'

Two halves:
  1. lookup_as_of() — query the parsed-fundamentals panel for one symbol at
     one date. Returns TTM revenue/net-income/EPS (sum of last 4 quarterly
     filings filed <= date) plus latest annual balance-sheet items.

  2. build_pit_panel() — wraps lookup_as_of() to produce a (symbol, asof_date)
     panel for use by strategies. Cheaper than calling lookup per rebalance.

Convention: 'filing_date' is when the result was publicly disclosed. This is
THE date a real strategy would have first seen the data.
"""
from __future__ import annotations

import pandas as pd


def lookup_as_of(
    parsed: pd.DataFrame,
    symbol: str,
    as_of: pd.Timestamp,
    prefer_consolidated: bool = True,
) -> dict | None:
    """Return canonical fundamentals available for `symbol` as of `as_of`.

    Output keys:
      ttm_revenue, ttm_net_income, ttm_eps   (sum of last 4 quarterly filings)
      latest_equity, latest_total_debt, latest_total_assets  (from last annual)
      latest_net_margin  (TTM net income / TTM revenue)
      latest_eps_current_quarter  (most recent quarterly EPS, NOT summed)
      n_quarters_used                       (1-4; <4 = limited TTM)
    """
    seen = parsed[
        (parsed["symbol"] == symbol)
        & (parsed["filing_date"] <= as_of)
    ]
    if seen.empty:
        return None

    # For quarterly data: prefer consolidated; if a quarter has both consolidated
    # and standalone filings, keep the consolidated one.
    if prefer_consolidated:
        # Sort so consolidated rows for a given period sort first within that period
        seen_q = seen.sort_values(
            ["period_end", "consolidated", "filing_date"],
            ascending=[True, False, True],
        ).drop_duplicates(subset=["period_end"], keep="first")
    else:
        seen_q = seen.sort_values(
            ["period_end", "consolidated", "filing_date"],
            ascending=[True, True, True],
        ).drop_duplicates(subset=["period_end"], keep="first")

    seen_q = seen_q.sort_values("period_end")
    last4 = seen_q.tail(4)
    if last4.empty:
        return None

    ttm_revenue = float(last4["revenue"].dropna().sum()) if last4["revenue"].notna().any() else None
    ttm_net_income = float(last4["net_income"].dropna().sum()) if last4["net_income"].notna().any() else None
    ttm_eps = float(last4["eps"].dropna().sum()) if last4["eps"].notna().any() else None
    # Sanity: only treat as full TTM if at least 3 of the 4 quarters had values
    n_q = len(last4)
    valid_rev = int(last4["revenue"].notna().sum())
    if valid_rev < 3:
        ttm_revenue = None
    if int(last4["net_income"].notna().sum()) < 3:
        ttm_net_income = None
    if int(last4["eps"].notna().sum()) < 3:
        ttm_eps = None

    net_margin = None
    if ttm_revenue and ttm_revenue > 0 and ttm_net_income is not None:
        net_margin = ttm_net_income / ttm_revenue

    # Annual balance-sheet items: pick the latest filing whose period_end is
    # March (FY-end) AND audited=True, with non-null equity.
    annual = seen[
        (seen["audited"]) & seen["equity"].notna()
    ].sort_values("period_end", ascending=False)
    if not annual.empty:
        a = annual.iloc[0]
        latest_equity = float(a["equity"]) if pd.notna(a["equity"]) else None
        latest_total_debt = float(a["total_debt"]) if pd.notna(a["total_debt"]) else None
        latest_total_assets = float(a["total_assets"]) if pd.notna(a["total_assets"]) else None
    else:
        latest_equity = latest_total_debt = latest_total_assets = None

    return {
        "ttm_revenue": ttm_revenue,
        "ttm_net_income": ttm_net_income,
        "ttm_eps": ttm_eps,
        "ttm_net_margin": net_margin,
        "latest_equity": latest_equity,
        "latest_total_debt": latest_total_debt,
        "latest_total_assets": latest_total_assets,
        "latest_eps_quarter": float(last4["eps"].iloc[-1]) if pd.notna(last4["eps"].iloc[-1]) else None,
        "latest_period_end": last4["period_end"].iloc[-1],
        "n_quarters_used": int(valid_rev),
    }


def build_pit_panel(
    parsed: pd.DataFrame,
    symbols: list[str],
    dates: list[pd.Timestamp],
    prefer_consolidated: bool = True,
) -> pd.DataFrame:
    """Produce a (symbol, asof_date) panel. One row per query."""
    rows: list[dict] = []
    for d in dates:
        for s in symbols:
            f = lookup_as_of(parsed, s, d, prefer_consolidated)
            if f is None:
                rows.append({"symbol": s, "asof_date": d, **{k: None for k in [
                    "ttm_revenue", "ttm_net_income", "ttm_eps", "ttm_net_margin",
                    "latest_equity", "latest_total_debt", "latest_total_assets",
                    "latest_eps_quarter", "latest_period_end", "n_quarters_used",
                ]}})
            else:
                rows.append({"symbol": s, "asof_date": d, **f})
    return pd.DataFrame(rows)
