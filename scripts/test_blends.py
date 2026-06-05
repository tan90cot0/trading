"""Sweep blend ratios of XS momentum + BH NIFTYBEES.

Question: at what BH weight do we beat plain BH on Sharpe AND on absolute
return? If no blend does, the strategy is dominated and not worth deploying
on this universe.

Runs at ₹1L on the extended (less-biased) stock universe + NIFTYBEES merged.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from backtest import engine, metrics
from backtest.costs import FeeModel
from config import PROJECT_ROOT
from market_data.fetch import load
from strategies.buy_and_hold import BuyAndHold
from strategies.cross_sectional_momentum import CrossSectionalMomentum
from strategies.momentum_plus_bh import MomentumPlusBH


BH_SYMBOL = "NIFTYBEES.NS"
CAPITAL = 100_000.0
# Use the parameters that performed best in the walk-forward sweep
# (lb=189, skip=0, top_n=5 was the recurring winner)
LOOKBACK = 189
SKIP = 0
TOP_N = 5


def build_combined_data() -> pd.DataFrame:
    """Merge ETF data (for NIFTYBEES) with extended stock universe."""
    stocks = load("stocks_extended_daily")
    etfs = load("etf_daily")
    bh_data = etfs[etfs["symbol"] == BH_SYMBOL]
    return pd.concat([stocks, bh_data], ignore_index=True).sort_values(
        ["symbol", "timestamp"]
    ).reset_index(drop=True)


def main() -> None:
    data = build_combined_data()
    stock_universe = sorted(
        s for s in data["symbol"].unique() if s != BH_SYMBOL
    )
    fees = FeeModel()

    blends = [0.0, 0.25, 0.50, 0.75, 1.0]

    runs = [("Pure BH NIFTYBEES",
             BuyAndHold(BH_SYMBOL))]
    for w in blends:
        runs.append((
            f"Mom {int((1-w)*100)}% + BH {int(w*100)}%",
            MomentumPlusBH(
                universe=stock_universe,
                bh_symbol=BH_SYMBOL,
                bh_weight=w,
                lookback_days=LOOKBACK,
                skip_days=SKIP,
                top_n=TOP_N,
            ),
        ))
    runs.append((
        f"Pure XS momentum (no BH anchor)",
        CrossSectionalMomentum(
            universe=stock_universe,
            lookback_days=LOOKBACK,
            skip_days=SKIP,
            top_n=TOP_N,
        ),
    ))

    rows: list[tuple[str, metrics.Metrics]] = []
    curves: dict[str, pd.DataFrame] = {}
    for label, strat in runs:
        result = engine.run(data, strat, CAPITAL, fees)
        m = metrics.compute(result.equity, result.trades)
        rows.append((label, m))
        curves[label] = result.equity

    print(f"All runs at ₹{CAPITAL:,.0f} capital, fees=real, "
          f"params lb={LOOKBACK} skip={SKIP} top_n={TOP_N}\n")
    print(metrics.format_table(rows))
    print()

    # Quick Sharpe-vs-return scatter to make tradeoff visible
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    for label, eq in curves.items():
        ax1.plot(eq["timestamp"], eq["equity"], label=label, linewidth=1.2)
    ax1.set_yscale("log")
    ax1.set_title("Equity curves by blend ratio")
    ax1.set_xlabel("Date"); ax1.set_ylabel("Equity (₹)")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Scatter: Sharpe vs CAGR
    pts = [(m.sharpe, m.cagr * 100, label) for label, m in rows]
    ax2.scatter([p[0] for p in pts], [p[1] for p in pts], s=80)
    for sharpe, cagr, label in pts:
        ax2.annotate(label, (sharpe, cagr), fontsize=8,
                     xytext=(5, 5), textcoords="offset points")
    bh_sharpe = next(m.sharpe for label, m in rows if label.startswith("Pure BH"))
    bh_cagr = next(m.cagr * 100 for label, m in rows if label.startswith("Pure BH"))
    ax2.axhline(bh_cagr, color="gray", linestyle="--", alpha=0.5, label=f"BH CAGR {bh_cagr:.1f}%")
    ax2.axvline(bh_sharpe, color="gray", linestyle=":", alpha=0.5, label=f"BH Sharpe {bh_sharpe:.2f}")
    ax2.set_xlabel("Sharpe ratio")
    ax2.set_ylabel("CAGR (%)")
    ax2.set_title("Tradeoff: Sharpe vs CAGR\n(want top-right of BH lines)")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.grid(True, alpha=0.3)

    out = PROJECT_ROOT / "data" / "reports" / "blend_sweep.png"
    fig.tight_layout(); fig.savefig(out, dpi=120)
    print(f"Saved plot: {out}")


if __name__ == "__main__":
    main()
