"""Backtest comparison: monthly vs signal-event rebalancing.

Same MultiFactorPIT strategy, two different rebalance gates. Question: does
signal-event mode (rebalance when picks change by >= K names) match or beat
the calendar-locked monthly version?
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from backtest import engine, metrics
from backtest.costs import FeeModel
from config import DATA_PROCESSED
from market_data.fetch import load
from strategies.buy_and_hold import BuyAndHold
from strategies.multi_factor_pit import MultiFactorPIT

CAPITAL = 100_000.0


def main() -> None:
    stocks = load("stocks_extended_daily")
    etfs = load("etf_daily")
    parsed = pd.read_parquet(DATA_PROCESSED / "parsed_fundamentals.parquet")
    universe = sorted(stocks["symbol"].unique().tolist())
    fees = FeeModel()

    base_kwargs = dict(
        universe=universe,
        parsed_fundamentals=parsed,
        lookback_days=189,
        skip_days=0,
        top_n=5,
        weight_momentum=1.0,
        weight_value=1.0,
        weight_quality=1.0,
    )

    runs = [
        ("BH NIFTYBEES (baseline)",
         BuyAndHold("NIFTYBEES.NS"), etfs),
        ("Monthly (current)",
         MultiFactorPIT(rebalance_mode="monthly", **base_kwargs), stocks),
        ("Signal-event threshold=1",
         MultiFactorPIT(rebalance_mode="signal_event",
                        signal_change_threshold=1, **base_kwargs), stocks),
        ("Signal-event threshold=2 (recommended)",
         MultiFactorPIT(rebalance_mode="signal_event",
                        signal_change_threshold=2, **base_kwargs), stocks),
        ("Signal-event threshold=3 (conservative)",
         MultiFactorPIT(rebalance_mode="signal_event",
                        signal_change_threshold=3, **base_kwargs), stocks),
    ]

    rows = []
    trade_details = []
    for label, strat, data in runs:
        print(f"Running {label}...")
        result = engine.run(data, strat, CAPITAL, fees)
        m = metrics.compute(result.equity, result.trades)
        rows.append((label, m))
        trade_details.append((label, len(result.trades), m.n_trades))
    print()
    print(metrics.format_table(rows))
    print()
    # Fee-vs-Sharpe summary
    print("Trade count by strategy:")
    for label, n_trades, _ in trade_details:
        print(f"  {label:<45} {n_trades:>5} trades")


if __name__ == "__main__":
    main()
