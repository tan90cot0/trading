"""Read-only status report for the paper-trading account.

Doesn't run a cycle, doesn't fetch data, doesn't modify state. Just prints
where you stand based on what's saved.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from live import state


def main() -> None:
    paper = state.load()
    if paper is None:
        print("No paper-trading state found. Run scripts/paper_trade.py first.")
        return

    eq_curve = paper.equity_curve
    if eq_curve:
        latest_eq = eq_curve[-1][1]
    else:
        latest_eq = paper.cash

    total_ret = latest_eq / paper.initial_capital - 1.0
    n_days = len(eq_curve)

    print(f"Strategy:           {paper.strategy_name}")
    print(f"Started:            {paper.created_at[:10]}")
    print(f"Initial capital:    ₹{paper.initial_capital:,.2f}")
    print(f"Current equity:     ₹{latest_eq:,.2f}")
    print(f"Total return:       {total_ret*100:+.2f}%")
    print(f"Days tracked:       {n_days}")
    print(f"Last rebalance:     {paper.last_rebalance or 'never'}")
    print(f"Cash:               ₹{paper.cash:,.2f}")
    print(f"Total trades:       {len(paper.trades)}")
    print()
    print(f"Positions ({len(paper.positions)}):")
    for sym, shares in sorted(paper.positions.items()):
        print(f"  {sym:20} {shares:10.4f} shares")

    if eq_curve:
        print()
        print("Recent equity (last 10 days):")
        for date_iso, eq in eq_curve[-10:]:
            ret_from_start = eq / paper.initial_capital - 1.0
            print(f"  {date_iso}   ₹{eq:>12,.2f}   ({ret_from_start*100:+6.2f}%)")

    # Recent trades
    if paper.trades:
        print()
        print("Last 10 trades:")
        recent = paper.trades[-10:]
        for t in recent:
            sign = "BUY " if t.shares > 0 else "SELL"
            print(f"  {t.timestamp[:10]}  {sign} {t.symbol:18} "
                  f"{abs(t.shares):8.2f} @ ₹{t.price:8.2f}  fee ₹{t.fee:5.0f}  ({t.note})")

    # Quick fee accounting
    total_fees = sum(t.fee for t in paper.trades)
    print()
    print(f"Cumulative fees paid: ₹{total_fees:,.2f} "
          f"({total_fees/paper.initial_capital*100:.2f}% of initial capital)")


if __name__ == "__main__":
    main()
