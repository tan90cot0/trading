"""Compare biased-snapshot multi-factor vs point-in-time multi-factor.

The biased version uses today's fundamentals at every historical date
(lookahead). The PIT version uses only fundamentals filed by the
rebalance date. If the PIT result is materially worse, lookahead was
inflating the signal. If it's comparable, the quality factor is real.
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
from config import PROJECT_ROOT, DATA_PROCESSED
from market_data.fetch import load
from market_data.fundamentals import load_snapshot
from strategies.buy_and_hold import BuyAndHold
from strategies.cross_sectional_momentum import CrossSectionalMomentum
from strategies.multi_factor import MultiFactorStrategy
from strategies.multi_factor_pit import MultiFactorPIT

CAPITAL = 100_000.0
LOOKBACK = 189
SKIP = 0
TOP_N = 5
BH_SYMBOL = "NIFTYBEES.NS"


def main() -> None:
    stocks = load("stocks_extended_daily")
    etfs = load("etf_daily")
    snapshot = load_snapshot()
    parsed_pit = pd.read_parquet(DATA_PROCESSED / "parsed_fundamentals.parquet")

    universe = sorted(stocks["symbol"].unique().tolist())
    pit_coverage = parsed_pit["symbol"].isin(universe).sum() / len(universe)
    print(f"Universe: {len(universe)} stocks")
    print(f"PIT fundamentals coverage: {parsed_pit['symbol'].nunique()} symbols ({pit_coverage*100:.0f}% of universe)")
    print(f"PIT total filings: {len(parsed_pit):,}\n")

    fees = FeeModel()

    runs: list[tuple[str, object, pd.DataFrame]] = [
        ("BH NIFTYBEES",
         BuyAndHold(BH_SYMBOL), etfs),

        ("Momentum only (no fundamentals)",
         CrossSectionalMomentum(universe=universe, lookback_days=LOOKBACK,
                                skip_days=SKIP, top_n=TOP_N), stocks),

        ("Multi-factor BIASED (snapshot, mom+qual)",
         MultiFactorStrategy(universe=universe, fundamentals=snapshot,
                             lookback_days=LOOKBACK, skip_days=SKIP, top_n=TOP_N,
                             weight_momentum=1.0, weight_value=0.0, weight_quality=1.0),
         stocks),

        ("Multi-factor PIT (mom+qual)",
         MultiFactorPIT(universe=universe, parsed_fundamentals=parsed_pit,
                        lookback_days=LOOKBACK, skip_days=SKIP, top_n=TOP_N,
                        weight_momentum=1.0, weight_value=0.0, weight_quality=1.0),
         stocks),

        ("Multi-factor PIT (mom+val+qual)",
         MultiFactorPIT(universe=universe, parsed_fundamentals=parsed_pit,
                        lookback_days=LOOKBACK, skip_days=SKIP, top_n=TOP_N,
                        weight_momentum=1.0, weight_value=1.0, weight_quality=1.0),
         stocks),

        ("Multi-factor PIT (mom 2x + qual 1x)",
         MultiFactorPIT(universe=universe, parsed_fundamentals=parsed_pit,
                        lookback_days=LOOKBACK, skip_days=SKIP, top_n=TOP_N,
                        weight_momentum=2.0, weight_value=0.0, weight_quality=1.0),
         stocks),
    ]

    rows: list[tuple[str, metrics.Metrics]] = []
    curves: dict[str, pd.DataFrame] = {}
    for label, strat, data in runs:
        print(f"Running {label}...")
        result = engine.run(data, strat, CAPITAL, fees)
        m = metrics.compute(result.equity, result.trades)
        rows.append((label, m))
        curves[label] = result.equity

    print()
    print(metrics.format_table(rows))
    print()
    print("KEY COMPARISON:")
    biased = next(m for label, m in rows if "BIASED" in label)
    pit_mq = next(m for label, m in rows if "PIT (mom+qual)" in label and "val" not in label)
    print(f"  Biased mom+qual: Sharpe {biased.sharpe:.3f}, CAGR {biased.cagr*100:+.1f}%")
    print(f"  PIT    mom+qual: Sharpe {pit_mq.sharpe:.3f}, CAGR {pit_mq.cagr*100:+.1f}%")
    print(f"  Sharpe difference (PIT - Biased): {pit_mq.sharpe - biased.sharpe:+.3f}")
    print(f"  → {'BIAS WAS DOING WORK' if biased.sharpe - pit_mq.sharpe > 0.15 else 'BIAS IMPACT MODEST — signal looks real'}")

    fig, ax = plt.subplots(figsize=(13, 8))
    for label, eq in curves.items():
        ax.plot(eq["timestamp"], eq["equity"], label=label, linewidth=1.2)
    ax.set_yscale("log")
    ax.set_title(f"PIT vs biased fundamentals (₹{CAPITAL:,.0f}, in-sample)")
    ax.set_xlabel("Date"); ax.set_ylabel("Equity (₹)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    out = PROJECT_ROOT / "data" / "reports" / "pit_vs_biased.png"
    fig.tight_layout(); fig.savefig(out, dpi=120)
    print(f"\nSaved plot: {out}")


if __name__ == "__main__":
    main()
