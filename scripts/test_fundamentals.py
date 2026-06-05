"""Compare momentum-only vs fundamentals-enhanced strategies.

Each strategy is run at ₹1L on the extended universe. We compare to BH
NIFTYBEES and to pure momentum, to see whether fundamentals add value.

CAVEAT: fundamentals are today's snapshot, applied to all historical dates.
Numbers here are biased UPWARD compared to true point-in-time results
(today's quality companies are by definition the ones that survived as
quality). Treat absolute numbers with skepticism; look at RELATIVE
performance between strategies on the same biased dataset.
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
from market_data.fundamentals import load_snapshot
from strategies.buy_and_hold import BuyAndHold
from strategies.cross_sectional_momentum import CrossSectionalMomentum
from strategies.multi_factor import MultiFactorStrategy
from strategies.quality_filtered_momentum import QualityFilteredMomentum

CAPITAL = 100_000.0
LOOKBACK = 189
SKIP = 0
TOP_N = 5
BH_SYMBOL = "NIFTYBEES.NS"


def main() -> None:
    stocks = load("stocks_extended_daily")
    etfs = load("etf_daily")
    fundamentals = load_snapshot()
    universe = sorted(stocks["symbol"].unique().tolist())
    fees = FeeModel()

    print(f"Universe: {len(universe)} stocks, fundamentals available for "
          f"{fundamentals['symbol'].isin(universe).sum()} of them\n")

    # Build several strategies
    runs: list[tuple[str, object, pd.DataFrame]] = [
        ("BH NIFTYBEES",
         BuyAndHold(BH_SYMBOL), etfs),

        ("Momentum (no fundamentals)",
         CrossSectionalMomentum(universe=universe, lookback_days=LOOKBACK,
                                skip_days=SKIP, top_n=TOP_N), stocks),

        ("Quality-filtered momentum (ROE>10, OM>5)",
         QualityFilteredMomentum(universe=universe, fundamentals=fundamentals,
                                 lookback_days=LOOKBACK, skip_days=SKIP, top_n=TOP_N,
                                 min_roe=0.10, min_operating_margin=0.05), stocks),

        ("Quality-filtered momentum (ROE>15, OM>10)",
         QualityFilteredMomentum(universe=universe, fundamentals=fundamentals,
                                 lookback_days=LOOKBACK, skip_days=SKIP, top_n=TOP_N,
                                 min_roe=0.15, min_operating_margin=0.10), stocks),

        ("Multi-factor mom+val+qual (1,1,1)",
         MultiFactorStrategy(universe=universe, fundamentals=fundamentals,
                             lookback_days=LOOKBACK, skip_days=SKIP, top_n=TOP_N,
                             weight_momentum=1.0, weight_value=1.0, weight_quality=1.0),
         stocks),

        ("Multi-factor mom+val+qual (2,1,1)",  # mom-tilted
         MultiFactorStrategy(universe=universe, fundamentals=fundamentals,
                             lookback_days=LOOKBACK, skip_days=SKIP, top_n=TOP_N,
                             weight_momentum=2.0, weight_value=1.0, weight_quality=1.0),
         stocks),

        ("Multi-factor mom+qual (1,0,1)",      # no value, just momentum+quality
         MultiFactorStrategy(universe=universe, fundamentals=fundamentals,
                             lookback_days=LOOKBACK, skip_days=SKIP, top_n=TOP_N,
                             weight_momentum=1.0, weight_value=0.0, weight_quality=1.0),
         stocks),

        ("Multi-factor val+qual only (0,1,1)",  # no momentum at all
         MultiFactorStrategy(universe=universe, fundamentals=fundamentals,
                             lookback_days=LOOKBACK, skip_days=SKIP, top_n=TOP_N,
                             weight_momentum=0.0, weight_value=1.0, weight_quality=1.0),
         stocks),
    ]

    rows: list[tuple[str, metrics.Metrics]] = []
    curves: dict[str, pd.DataFrame] = {}
    for label, strat, data in runs:
        result = engine.run(data, strat, CAPITAL, fees)
        m = metrics.compute(result.equity, result.trades)
        rows.append((label, m))
        curves[label] = result.equity
        univ_size = getattr(strat, "universe", None)
        size_note = f" [universe={len(univ_size)}]" if isinstance(univ_size, list) else ""
        print(f"  ran {label}{size_note}")
    print()

    print(metrics.format_table(rows))
    print()
    print("⚠️  ALL fundamentals strategies use TODAY's snapshot of ratios applied")
    print("    to ALL historical dates. This is lookahead-biased. Treat numbers")
    print("    as DIRECTIONAL evidence only — relative comparison is more honest")
    print("    than absolute levels.")

    fig, ax = plt.subplots(figsize=(13, 8))
    for label, eq in curves.items():
        ax.plot(eq["timestamp"], eq["equity"], label=label, linewidth=1.0)
    ax.set_yscale("log")
    ax.set_title(f"Momentum vs fundamentals-enhanced (₹{CAPITAL:,.0f}, in-sample, biased)")
    ax.set_xlabel("Date"); ax.set_ylabel("Equity (₹)")
    ax.legend(loc="upper left", fontsize=7)
    ax.grid(True, alpha=0.3)
    out = PROJECT_ROOT / "data" / "reports" / "fundamentals_compare.png"
    fig.tight_layout(); fig.savefig(out, dpi=120)
    print(f"\nSaved plot: {out}")


if __name__ == "__main__":
    main()
