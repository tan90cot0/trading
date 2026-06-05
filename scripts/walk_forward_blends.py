"""Walk-forward blends: confirm in-sample blend gains survive OOS.

Approach:
  1. Walk-forward select the best momentum combo each year (same as
     walk_forward_xs_compare.py, on the extended universe).
  2. Stitch the OOS daily returns of the walk-forward momentum strategy.
  3. Stitch the OOS daily returns of BH NIFTYBEES over the same span.
  4. For each blend weight w, compute:
       daily_return_blended = w * mom_return + (1-w) * bh_return
     This is equivalent to a daily-rebalanced fixed-mix portfolio. Monthly
     rebalancing would give nearly identical numbers (the difference is tiny
     for daily-vol assets over month-long horizons).
  5. Report Sharpe / CAGR / DD for each blend.

If a 50/50 blend keeps an alpha edge with a Sharpe materially > BH alone,
that's a real, deployable improvement.
"""
from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import engine, metrics
from backtest.costs import FeeModel
from config import PROJECT_ROOT
from market_data.fetch import load
from strategies.buy_and_hold import BuyAndHold
from strategies.cross_sectional_momentum import CrossSectionalMomentum

LOOKBACKS = [63, 126, 189, 252]
SKIPS = [0, 21]
TOP_NS = [5, 10, 15, 20]
TRAIN_YEARS = 3
TEST_YEARS = 1
CAPITAL = 100_000.0
BH_SYMBOL = "NIFTYBEES.NS"
BLEND_WEIGHTS = [0.0, 0.25, 0.50, 0.75, 1.0]   # weight on BH (rest on momentum)


@dataclass
class Combo:
    lookback: int
    skip: int
    top_n: int

    def label(self) -> str:
        return f"lb{self.lookback}_sk{self.skip}_top{self.top_n}"

    def make(self, universe: list[str]) -> CrossSectionalMomentum:
        return CrossSectionalMomentum(
            universe=universe, lookback_days=self.lookback,
            skip_days=self.skip, top_n=self.top_n,
        )


def sharpe_in_window(eq: pd.Series, start, end) -> float:
    seg = eq.loc[(eq.index >= start) & (eq.index < end)]
    if len(seg) < 30:
        return float("nan")
    rets = seg.pct_change().dropna()
    if rets.std(ddof=1) == 0:
        return 0.0
    return float(rets.mean() / rets.std(ddof=1) * np.sqrt(252))


def stitched_daily_returns(selections, equity_by_label) -> pd.Series:
    """Build a single OOS daily-return series by chaining selected combos."""
    pieces = []
    last = None
    for start, end, label in selections:
        eq = equity_by_label[label]
        seg = eq.loc[(eq.index >= start) & (eq.index < end)]
        if seg.empty:
            continue
        rets = seg.pct_change().fillna(0.0)
        if last is not None:
            rets = rets[rets.index > last]
        if rets.empty:
            continue
        pieces.append(rets)
        last = rets.index[-1]
    return pd.concat(pieces).sort_index()


def metrics_from_returns(returns: pd.Series, initial: float) -> metrics.Metrics:
    eq = initial * (1 + returns).cumprod()
    eq_df = pd.DataFrame({"timestamp": eq.index, "equity": eq.values})
    return metrics.compute(eq_df, pd.DataFrame(columns=["timestamp"]))


def main() -> None:
    stocks = load("stocks_extended_daily")
    etfs = load("etf_daily")
    universe = sorted(stocks["symbol"].unique().tolist())
    fees = FeeModel()

    # 1. Pre-compute equity curves for all momentum combos
    combos = [Combo(lb, sk, tn) for lb, sk, tn in itertools.product(LOOKBACKS, SKIPS, TOP_NS)]
    print(f"Pre-computing {len(combos)} momentum combos at ₹{CAPITAL:,.0f}...")
    equity_by_label: dict[str, pd.Series] = {}
    for i, c in enumerate(combos, start=1):
        result = engine.run(stocks, c.make(universe), CAPITAL, fees)
        equity_by_label[c.label()] = result.equity.set_index("timestamp")["equity"].astype(float)
    print()

    first_date = min(eq.index.min() for eq in equity_by_label.values())
    last_date = max(eq.index.max() for eq in equity_by_label.values())

    # 2. Walk-forward select momentum combo per year
    test_year_starts = pd.date_range(
        start=pd.Timestamp(first_date.year + TRAIN_YEARS, 1, 1),
        end=last_date, freq="YS",
    )
    test_year_starts = [t for t in test_year_starts
                        if t + pd.DateOffset(years=TEST_YEARS) <= last_date + pd.Timedelta(days=1)]

    selections = []
    log_rows = []
    for ts in test_year_starts:
        te = ts + pd.DateOffset(years=TEST_YEARS)
        trs = ts - pd.DateOffset(years=TRAIN_YEARS)
        scored = [(l, sharpe_in_window(eq, trs, ts))
                  for l, eq in equity_by_label.items()]
        scored = [(l, s) for l, s in scored if not np.isnan(s)]
        scored.sort(key=lambda x: x[1], reverse=True)
        if scored:
            best_label, best_train = scored[0]
            selections.append((ts, te, best_label))
            log_rows.append({"test_year": ts.year, "selected": best_label,
                             "train_sharpe": round(best_train, 3)})

    print("Walk-forward selections:")
    print(pd.DataFrame(log_rows).to_string(index=False))
    print()

    # 3. OOS momentum daily returns
    mom_returns = stitched_daily_returns(selections, equity_by_label)
    oos_start = mom_returns.index.min()
    oos_end = mom_returns.index.max()

    # 4. BH NIFTYBEES daily returns over same span
    bh_result = engine.run(etfs, BuyAndHold(BH_SYMBOL), CAPITAL, fees)
    bh_eq = bh_result.equity.set_index("timestamp")["equity"].astype(float)
    bh_returns = bh_eq.pct_change().fillna(0.0)
    bh_returns = bh_returns.loc[(bh_returns.index >= oos_start) & (bh_returns.index <= oos_end)]

    # Align indices (in case of trading-day mismatches between ETF and stock data)
    aligned = pd.DataFrame({"mom": mom_returns, "bh": bh_returns}).dropna()
    print(f"OOS span: {oos_start.date()} -> {oos_end.date()} ({len(aligned)} trading days)\n")

    # 5. Build blended series and measure each
    rows: list[tuple[str, metrics.Metrics]] = []
    eq_curves: dict[str, pd.Series] = {}
    for w in BLEND_WEIGHTS:
        blended = w * aligned["bh"] + (1 - w) * aligned["mom"]
        m = metrics_from_returns(blended, CAPITAL)
        label = f"Mom {int((1-w)*100)}% + BH {int(w*100)}%"
        rows.append((label, m))
        eq_curves[label] = CAPITAL * (1 + blended).cumprod()

    # Pure BH benchmark for the same span
    bh_only = metrics_from_returns(aligned["bh"], CAPITAL)
    rows.append(("Pure BH NIFTYBEES (same span)", bh_only))
    eq_curves["Pure BH NIFTYBEES"] = CAPITAL * (1 + aligned["bh"]).cumprod()

    print("=== OOS blend comparison (₹1L, walk-forward) ===")
    print(metrics.format_table(rows))
    print()

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    for label, eq in eq_curves.items():
        ax1.plot(eq.index, eq.values, label=label, linewidth=1.2)
    ax1.set_yscale("log")
    ax1.set_title(f"OOS blended portfolios at ₹{CAPITAL:,.0f}")
    ax1.set_xlabel("Date"); ax1.set_ylabel("Equity (₹)")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    pts = [(m.sharpe, m.cagr * 100, label) for label, m in rows]
    ax2.scatter([p[0] for p in pts], [p[1] for p in pts], s=80)
    for sharpe, cagr, label in pts:
        ax2.annotate(label, (sharpe, cagr), fontsize=8,
                     xytext=(5, 5), textcoords="offset points")
    bh_pt = next(p for p in pts if p[2].startswith("Pure BH"))
    ax2.axhline(bh_pt[1], color="gray", linestyle="--", alpha=0.5)
    ax2.axvline(bh_pt[0], color="gray", linestyle=":", alpha=0.5)
    ax2.set_xlabel("Sharpe ratio"); ax2.set_ylabel("CAGR (%)")
    ax2.set_title("Tradeoff: OOS Sharpe vs CAGR\n(want top-right of BH lines)")
    ax2.grid(True, alpha=0.3)

    out = PROJECT_ROOT / "data" / "reports" / "walk_forward_blends.png"
    fig.tight_layout(); fig.savefig(out, dpi=120)
    print(f"Saved plot: {out}")


if __name__ == "__main__":
    main()
