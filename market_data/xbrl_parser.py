"""Parse Indian financial-results XBRL (in-bse-fin taxonomy).

Indian XBRL filings tag every fact with a `contextRef`, which points to a
context element specifying the period. Same fact name often appears multiple
times under different contexts:
  - Current quarter (duration)
  - Year-to-date current year (duration)
  - Same quarter previous year (duration)
  - End-of-quarter balance sheet (instant)
  - And more (segments, dimensions, etc.)

We extract per-fact values for the period that matches the filing's stated
`fromDate/toDate` (quarterly duration) and `toDate` (instant). Multiple
matching contexts are reconciled by preferring the one with the *fewest*
dimensions (xbrldi:explicitMember children) — the "raw" company-wide value.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from lxml import etree

NS = {
    "xbrli": "http://www.xbrl.org/2003/instance",
    "xbrldi": "http://xbrl.org/2006/xbrldi",
    "link": "http://www.xbrl.org/2003/linkbase",
}
NS_FIN_PREFIX = "{http://www.bseindia.com/xbrl/fin/"
NS_FIN_TAG = "}"

# Indian XBRL has two main taxonomies:
#   - Non-banks (RevenueFromOperations, ProfitLossForPeriod, ...)
#   - Banks (InterestEarned, ProfitLossForThePeriod, ...)
# Plus minor schema-version differences (2019-09-30 vs 2020-03-31). We pull
# every field we know about; downstream canonicalization picks the right one.

DURATION_FIELDS = [
    # Non-bank revenue/income
    "RevenueFromOperations",
    "Income",
    "Expenses",
    # Bank revenue/income
    "InterestEarned",
    "InterestExpended",
    "OtherIncome",
    "OperatingProfitBeforeProvisionAndContingencies",
    "ExpenditureExcludingProvisionsAndContingencies",
    # Profit lines (both schemas have variants)
    "ProfitBeforeTax",
    "ProfitLossForPeriod",                    # non-bank
    "ProfitLossForThePeriod",                 # bank
    "ProfitOrLossAttributableToOwnersOfParent",
    "ProfitLossAfterTaxesMinorityInterestAndShareOfProfitLossOfAssociates",  # bank
    "ProfitLossFromOrdinaryActivitiesAfterTax",
    "ProfitLossFromOrdinaryActivitiesBeforeTax",
    "ProfitBeforeExceptionalItemsAndTax",
    # EPS (different names by schema)
    "BasicEarningsLossPerShareFromContinuingOperations",
    "DilutedEarningsLossPerShareFromContinuingOperations",
    "BasicEarningsPerShareAfterExtraordinaryItems",
    "DilutedEarningsPerShareAfterExtraordinaryItems",
    "BasicEarningsPerShareBeforeExtraordinaryItems",
    "DilutedEarningsPerShareBeforeExtraordinaryItems",
]

INSTANT_FIELDS = [
    # Non-bank balance sheet
    "Assets",
    "Liabilities",
    "Equity",
    "EquityAttributableToOwnersOfParent",
    "EquityShareCapital",
    "OtherEquity",
    "BorrowingsCurrent",
    "BorrowingsNoncurrent",
    "CurrentAssets",
    "NoncurrentAssets",
    "CurrentLiabilities",
    "NoncurrentLiabilities",
    # Both
    "PaidUpValueOfEquityShareCapital",
    "FaceValueOfEquityShareCapital",
    "DebtEquityRatio",
    # Bank-specific
    "Capital",
    "ReservesAndSurplus",
    "Deposits",
    "Borrowings",
    "TotalCapitalAndLiabilities",
    "TotalAssets",
    "Advances",
    "Investments",
    "GrossNonPerformingAssets",
    "NetNonPerformingAssets",
]


def _first_non_null(facts: dict, names: list[str]) -> float | None:
    for n in names:
        v = facts.get(n)
        if v is not None:
            return v
    return None


def canonicalize(facts: dict) -> dict:
    """Map raw XBRL fields to canonical names used by strategies.

    Returns a dict with these keys (any may be None if the filing didn't have them):
      revenue:     top-line revenue (non-bank) or interest+other income (bank)
      net_income:  attributable to owners of parent if present, else next best
      eps:         basic EPS, current-period
      equity:      total shareholders' equity / book value
      total_debt:  current + noncurrent borrowings (non-bank) or bank borrowings
      total_assets:
    """
    revenue = facts.get("RevenueFromOperations")
    if revenue is None:
        ie = facts.get("InterestEarned")
        oi = facts.get("OtherIncome")
        if ie is not None or oi is not None:
            revenue = (ie or 0.0) + (oi or 0.0)

    net_income = _first_non_null(facts, [
        "ProfitOrLossAttributableToOwnersOfParent",
        "ProfitLossAfterTaxesMinorityInterestAndShareOfProfitLossOfAssociates",
        "ProfitLossForPeriod",
        "ProfitLossForThePeriod",
        "ProfitLossFromOrdinaryActivitiesAfterTax",
    ])

    eps = _first_non_null(facts, [
        "BasicEarningsLossPerShareFromContinuingOperations",
        "BasicEarningsPerShareAfterExtraordinaryItems",
        "BasicEarningsPerShareBeforeExtraordinaryItems",
    ])

    equity = _first_non_null(facts, [
        "EquityAttributableToOwnersOfParent",
        "Equity",
    ])
    if equity is None:
        # Bank fallback: Capital + Reserves & Surplus
        cap = facts.get("Capital") or facts.get("EquityShareCapital")
        res = facts.get("ReservesAndSurplus")
        if cap is not None and res is not None:
            equity = cap + res

    total_debt = None
    bc = facts.get("BorrowingsCurrent")
    bnc = facts.get("BorrowingsNoncurrent")
    if bc is not None or bnc is not None:
        total_debt = (bc or 0.0) + (bnc or 0.0)
    elif facts.get("Borrowings") is not None:
        total_debt = facts["Borrowings"]

    total_assets = _first_non_null(facts, ["Assets", "TotalAssets"])

    return {
        "revenue": revenue,
        "net_income": net_income,
        "eps": eps,
        "equity": equity,
        "total_debt": total_debt,
        "total_assets": total_assets,
        "profit_before_tax": facts.get("ProfitBeforeTax"),
        "expenses": facts.get("Expenses") or facts.get("ExpenditureExcludingProvisionsAndContingencies"),
    }


@dataclass
class Context:
    cid: str
    kind: str       # "D" duration or "I" instant
    start: str | None
    end: str
    n_dimensions: int    # number of xbrldi:explicitMember children (segments etc.)


def _parse_contexts(root: etree._Element) -> dict[str, Context]:
    contexts: dict[str, Context] = {}
    for c in root.findall("xbrli:context", NS):
        cid = c.get("id")
        period = c.find("xbrli:period", NS)
        start = period.find("xbrli:startDate", NS)
        end = period.find("xbrli:endDate", NS)
        instant = period.find("xbrli:instant", NS)
        entity = c.find("xbrli:entity", NS)
        # Dimensions can be in either xbrli:segment (newer) or xbrli:scenario (older).
        segment = entity.find("xbrli:segment", NS) if entity is not None else None
        scenario = c.find("xbrli:scenario", NS)
        n_dim = 0
        for parent in (segment, scenario):
            if parent is not None:
                n_dim += len(parent.findall("xbrldi:explicitMember", NS))
        if instant is not None:
            contexts[cid] = Context(cid, "I", None, instant.text, n_dim)
        elif start is not None and end is not None:
            contexts[cid] = Context(cid, "D", start.text, end.text, n_dim)
    return contexts


# Indian XBRL fiscal year convention: April -> March.
def _fy_start(period_end: pd.Timestamp) -> pd.Timestamp:
    """Return April 1 of the fiscal year containing period_end."""
    fy_start_year = period_end.year if period_end.month >= 4 else period_end.year - 1
    return pd.Timestamp(fy_start_year, 4, 1)


def _add_inferred_base_contexts(
    contexts: dict[str, Context],
    root: etree._Element,
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
) -> None:
    """Old NSE filings reference OneD/FourD/OneI but never define them.

    Convention (verified by comparison with newer well-formed filings):
      OneD : the current-period duration (period_start, period_end) — the QUARTER
      FourD: the year-to-date duration (FY start through period_end)
      OneI : instant at period_end (balance sheet)
      TwoD : the same quarter, previous year
      ThreeD: prior FY YTD ending at the same offset
      FiveD : sometimes seen — previous FY full year duration

    Only inserts these if they're referenced as contextRef somewhere AND not
    already in `contexts`. Inserts with n_dim=0 (company-wide).
    """
    refs = set()
    for el in root.iter():
        ref = el.get("contextRef") if hasattr(el, "get") else None
        if ref:
            refs.add(ref)

    fy_start = _fy_start(period_end)
    prev_year = period_end - pd.DateOffset(years=1)
    prev_fy_start = _fy_start(prev_year)
    prev_fy_end = pd.Timestamp(fy_start.year, 3, 31)  # FY-1 ended March 31 just before fy_start

    inferred = {
        "OneD":   ("D", period_start.strftime("%Y-%m-%d"), period_end.strftime("%Y-%m-%d")),
        "FourD":  ("D", fy_start.strftime("%Y-%m-%d"),     period_end.strftime("%Y-%m-%d")),
        "OneI":   ("I", None,                              period_end.strftime("%Y-%m-%d")),
        "TwoD":   ("D", (period_start - pd.DateOffset(years=1)).strftime("%Y-%m-%d"),
                        prev_year.strftime("%Y-%m-%d")),
        "ThreeD": ("D", prev_fy_start.strftime("%Y-%m-%d"), prev_year.strftime("%Y-%m-%d")),
        "FiveD":  ("D", prev_fy_start.strftime("%Y-%m-%d"), prev_fy_end.strftime("%Y-%m-%d")),
        "TwoI":   ("I", None,                              prev_year.strftime("%Y-%m-%d")),
        "FourI":  ("I", None,                              fy_start.strftime("%Y-%m-%d")),
        "FiveI":  ("I", None,                              prev_fy_end.strftime("%Y-%m-%d")),
    }
    for cid, (kind, start, end) in inferred.items():
        if cid in refs and cid not in contexts:
            contexts[cid] = Context(cid, kind, start, end, 0)


def _to_float(s: str | None) -> float | None:
    if s is None:
        return None
    s = s.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_xbrl(
    xml_bytes: bytes,
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
) -> dict[str, float | None]:
    """Extract key fields from one XBRL filing.

    period_start/end are the quarter-or-year duration this filing covers. We
    prefer values tagged to a context matching this exact (start, end) with
    no dimensions (the company-wide aggregate).

    For balance sheet items, period_end is used as the instant.
    """
    root = etree.fromstring(xml_bytes)
    contexts = _parse_contexts(root)
    _add_inferred_base_contexts(contexts, root, period_start, period_end)

    target_start = period_start.strftime("%Y-%m-%d")
    target_end = period_end.strftime("%Y-%m-%d")

    # Pre-bucket contexts by what they match
    duration_matches = sorted(
        (c for c in contexts.values()
         if c.kind == "D" and c.start == target_start and c.end == target_end),
        key=lambda c: c.n_dimensions,
    )
    instant_matches = sorted(
        (c for c in contexts.values()
         if c.kind == "I" and c.end == target_end),
        key=lambda c: c.n_dimensions,
    )

    preferred_duration = {c.cid for c in duration_matches if c.n_dimensions == duration_matches[0].n_dimensions} if duration_matches else set()
    preferred_instant = {c.cid for c in instant_matches if c.n_dimensions == instant_matches[0].n_dimensions} if instant_matches else set()

    out: dict[str, float | None] = {f: None for f in DURATION_FIELDS + INSTANT_FIELDS}

    for el in root:
        tag = el.tag
        if not tag.startswith(NS_FIN_PREFIX):
            continue
        name = tag.split(NS_FIN_TAG, 1)[1]
        ctx_ref = el.get("contextRef")
        if ctx_ref is None:
            continue
        if name in DURATION_FIELDS and ctx_ref in preferred_duration and out[name] is None:
            out[name] = _to_float(el.text)
        elif name in INSTANT_FIELDS and ctx_ref in preferred_instant and out[name] is None:
            out[name] = _to_float(el.text)

    return out


def parse_quarterly_filing(
    xml_bytes: bytes,
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
    consolidated: bool,
) -> dict:
    """Parse one filing and return raw + canonical fields together."""
    raw = parse_xbrl(xml_bytes, period_start, period_end)
    canon = canonicalize(raw)

    net_margin = None
    if canon["revenue"] and canon["revenue"] > 0 and canon["net_income"] is not None:
        net_margin = canon["net_income"] / canon["revenue"]

    return {
        **raw,
        **{f"_{k}": v for k, v in canon.items()},
        "period_start": period_start,
        "period_end": period_end,
        "consolidated": consolidated,
        "_net_margin": net_margin,
    }
