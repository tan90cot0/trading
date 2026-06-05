"""Paper broker: simulates fills using the SAME fee/slippage model as backtest.

The point of paper trading is to verify that the strategy code behaves the
same way against live data as it does against historical data. We use the
identical cost model so any difference between paper P&L and backtest P&L
attributable to friction is reproducible — not a calibration drift.
"""
from __future__ import annotations

from datetime import datetime

import pandas as pd

from backtest.costs import FeeModel
from live.state import PaperState, PaperTrade


def value_portfolio(state: PaperState, prices: dict[str, float]) -> float:
    eq = state.cash
    for sym, n in state.positions.items():
        if n == 0:
            continue
        if sym in prices:
            eq += n * prices[sym]
        # Missing price → ignore (will reconcile on next bar)
    return eq


def rebalance(
    state: PaperState,
    target_weights: dict[str, float],
    open_prices: dict[str, float],
    timestamp: pd.Timestamp,
    fees: FeeModel,
) -> list[PaperTrade]:
    """Move portfolio toward target weights using open_prices. Returns trades made."""
    available = {s: p for s, p in open_prices.items() if p and p > 0}
    invalid = [s for s in target_weights if s not in available]
    if invalid:
        return []  # don't trade if any target has no price (be conservative)

    weight_sum = sum(target_weights.values())
    if weight_sum > 1.0 + 1e-9:
        raise ValueError(f"target weights sum to {weight_sum:.4f} > 1.0")

    equity = value_portfolio(state, available)
    if equity <= 0:
        return []

    desired_shares = {
        sym: (w * equity) / available[sym]
        for sym, w in target_weights.items()
    }
    all_symbols = set(state.positions) | set(desired_shares)
    ts_iso = timestamp.isoformat()

    trades: list[PaperTrade] = []

    # Phase 1: sells
    for sym in all_symbols:
        if sym not in available:
            continue  # can't sell what has no quote today
        target_n = desired_shares.get(sym, 0.0)
        delta = target_n - state.positions.get(sym, 0.0)
        if delta < -1e-9:
            price = fees.fill_price(side=-1, ref_price=available[sym])
            notional = abs(delta) * price
            fee = fees.fee(notional)
            state.cash += abs(delta) * price - fee
            state.positions[sym] = state.positions.get(sym, 0.0) + delta
            if abs(state.positions[sym]) < 1e-9:
                state.positions.pop(sym, None)
            trades.append(PaperTrade(
                timestamp=ts_iso, symbol=sym, shares=delta, price=price,
                fee=fee, notional=notional, note="rebalance sell",
            ))

    # Phase 2: buys (clamped to available cash, same logic as backtest engine)
    for sym in all_symbols:
        if sym not in available:
            continue
        target_n = desired_shares.get(sym, 0.0)
        delta = target_n - state.positions.get(sym, 0.0)
        if delta <= 1e-9:
            continue
        price = fees.fill_price(side=+1, ref_price=available[sym])
        budget = state.cash - fees.min_per_trade
        if budget <= 0:
            continue
        max_notional = budget / (1.0 + fees.pct_per_side)
        max_shares = max_notional / price
        delta = min(delta, max_shares)
        if delta <= 1e-9:
            continue
        notional = delta * price
        fee = fees.fee(notional)
        if notional + fee > state.cash + 1e-9:
            continue
        state.cash -= notional + fee
        state.positions[sym] = state.positions.get(sym, 0.0) + delta
        trades.append(PaperTrade(
            timestamp=ts_iso, symbol=sym, shares=delta, price=price,
            fee=fee, notional=notional, note="rebalance buy",
        ))

    state.trades.extend(trades)
    return trades


def mark_to_market(
    state: PaperState,
    close_prices: dict[str, float],
    date: pd.Timestamp,
) -> float:
    """Upsert today's equity into the curve (one row per calendar date)."""
    eq = value_portfolio(state, close_prices)
    date_iso = date.date().isoformat()
    if state.equity_curve and state.equity_curve[-1][0] == date_iso:
        state.equity_curve[-1] = (date_iso, eq)
    else:
        state.equity_curve.append((date_iso, eq))
    return eq
