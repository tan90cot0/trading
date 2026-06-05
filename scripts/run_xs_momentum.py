"""Baseline run of cross-sectional momentum at multiple capital levels.

The point of running at multiple capital levels is to separate gross alpha
(does the strategy work at all?) from net alpha (does it work for *you* at
₹10k given ₹20-minimum brokerage?).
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
from backtest.costs import FeeModel, ZERO_COST
from config import NIFTY_100_UNIVERSE, PROJECT_ROOT
from market_data.fetch import load
from strategies.buy_and_hold import BuyAndHold
from strategies.cross_sectional_momentum import CrossSectionalMomentum


def main() -> None:
    stocks = load("stocks_daily")
    etfs = load("etf_daily")

    universe = sorted(stocks["symbol"].unique().tolist())
    print(f"Stock universe: {len(universe)} tickers, "
          f"{stocks['timestamp'].min().date()} -> {stocks['timestamp'].max().date()}\n")

    fees_real = FeeModel()      # ₹20 min, 0.05% pct, 0.05% slippage
    fees_zero = ZERO_COST

    capital_scenarios = [
        ("₹10k",   10_000.0,  fees_real),
        ("₹1L",   100_000.0,  fees_real),
        ("₹10L", 1_000_000.0, fees_real),
        ("₹10k zero-fee", 10_000.0, fees_zero),  # the gross-alpha view
    ]

    strat_configs = [
        ("xs_mom top5  lb126 skip21",
         dict(lookback_days=126, skip_days=21, top_n=5)),
        ("xs_mom top10 lb126 skip21",
         dict(lookback_days=126, skip_days=21, top_n=10)),
        ("xs_mom top10 lb252 skip21",
         dict(lookback_days=252, skip_days=21, top_n=10)),
        ("xs_mom top10 lb63  skip0",
         dict(lookback_days=63, skip_days=0, top_n=10)),
    ]

    rows: list[tuple[str, metrics.Metrics]] = []
    equity_curves: dict[str, pd.DataFrame] = {}

    for cap_label, cap, fees in capital_scenarios:
        # Buy-and-hold baseline at this capital
        bh = engine.run(etfs, BuyAndHold("NIFTYBEES.NS"), cap, fees)
        bh_m = metrics.compute(bh.equity, bh.trades)
        label = f"BH NIFTYBEES @ {cap_label}"
        rows.append((label, bh_m))
        equity_curves[label] = bh.equity

        for sname, kwargs in strat_configs:
            strat = CrossSectionalMomentum(universe=universe, **kwargs)
            result = engine.run(stocks, strat, cap, fees)
            m = metrics.compute(result.equity, result.trades)
            label = f"{sname} @ {cap_label}"
            rows.append((label, m))
            equity_curves[label] = result.equity

    print(metrics.format_table(rows))
    print()

    # Equity-curve plot for the ₹10k vs ₹10L vs zero-fee comparison.
    fig, ax = plt.subplots(figsize=(13, 7))
    for label, eq in equity_curves.items():
        eq_norm = eq.copy()
        eq_norm["equity"] = eq_norm["equity"] / eq_norm["equity"].iloc[0]
        ax.plot(eq_norm["timestamp"], eq_norm["equity"], label=label, linewidth=1.0)
    ax.set_yscale("log")
    ax.set_title("Cross-sectional momentum vs BH NIFTYBEES, by capital level\n(normalized to 1.0 at start)")
    ax.set_xlabel("Date"); ax.set_ylabel("Equity (normalized)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=7, ncol=2)

    out_dir = PROJECT_ROOT / "data" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "xs_momentum_capital_scenarios.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"Saved plot: {out_path}")


if __name__ == "__main__":
    main()
