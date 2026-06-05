"""Run all strategies against the cached ETF data and print a summary table."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

from backtest import engine, metrics
from backtest.costs import FeeModel, ZERO_COST
from config import ETF_UNIVERSE, INITIAL_CAPITAL_INR, PROJECT_ROOT
from market_data.fetch import load
from strategies.buy_and_hold import BuyAndHold
from strategies.etf_rotation import ETFRotation
from strategies.random_walk import RandomWalk


def main() -> None:
    data = load("etf_daily")
    print(f"Loaded {len(data):,} rows, "
          f"{data['timestamp'].min().date()} -> {data['timestamp'].max().date()}\n")

    fees_real = FeeModel()       # ~Dhan equity delivery
    fees_zero = ZERO_COST        # for sanity-check expected returns

    runs = [
        # Sanity checks: with zero fees, buy-and-hold should match the ETF's return.
        ("BH NIFTYBEES (zero fees)",
         BuyAndHold("NIFTYBEES.NS"), fees_zero),
        ("BH GOLDBEES (zero fees)",
         BuyAndHold("GOLDBEES.NS"), fees_zero),
        ("BH NIFTYBEES (real fees)",
         BuyAndHold("NIFTYBEES.NS"), fees_real),

        # Random walk: with zero fees should roughly match universe average return.
        # With real fees, frequent rebalancing on tiny capital should bleed heavily.
        ("Random seed=1 (zero fees)",
         RandomWalk(ETF_UNIVERSE, seed=1), fees_zero),
        ("Random seed=2 (zero fees)",
         RandomWalk(ETF_UNIVERSE, seed=2), fees_zero),
        ("Random seed=1 (real fees)",
         RandomWalk(ETF_UNIVERSE, seed=1), fees_real),
        ("Random seed=2 (real fees)",
         RandomWalk(ETF_UNIVERSE, seed=2), fees_real),

        # The real strategy: top-2 momentum, monthly rebalance, with cash fallback.
        ("ETF rotation top2 lb=63 (real fees)",
         ETFRotation(ETF_UNIVERSE, lookback_days=63, top_n=2,
                     cash_symbol="LIQUIDBEES.NS"), fees_real),
        ("ETF rotation top1 lb=63 (real fees)",
         ETFRotation(ETF_UNIVERSE, lookback_days=63, top_n=1,
                     cash_symbol="LIQUIDBEES.NS"), fees_real),
        ("ETF rotation top2 lb=126 (real fees)",
         ETFRotation(ETF_UNIVERSE, lookback_days=126, top_n=2,
                     cash_symbol="LIQUIDBEES.NS"), fees_real),
    ]

    rows: list[tuple[str, metrics.Metrics]] = []
    equity_curves: dict[str, list[tuple]] = {}

    for label, strat, fees in runs:
        result = engine.run(
            data=data,
            strategy=strat,
            initial_cash=INITIAL_CAPITAL_INR,
            fees=fees,
        )
        m = metrics.compute(result.equity, result.trades)
        rows.append((label, m))
        equity_curves[label] = result.equity

    print(metrics.format_table(rows))
    print()

    # Plot equity curves
    fig, ax = plt.subplots(figsize=(12, 7))
    for label, eq in equity_curves.items():
        ax.plot(eq["timestamp"], eq["equity"], label=label, linewidth=1.0)
    ax.set_title("Strategy equity curves (₹10,000 starting capital)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity (₹)")
    ax.set_yscale("log")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    out_dir = PROJECT_ROOT / "data" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "equity_curves.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"Saved plot: {out_path}")


if __name__ == "__main__":
    main()
