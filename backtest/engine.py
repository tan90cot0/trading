"""Event-driven backtest engine.

Per bar t the order of events is:

    1. Execute any rebalance scheduled at the previous bar, using OPEN(t) prices.
    2. Mark the portfolio at CLOSE(t).
    3. Pass history-through-CLOSE(t) to the strategy. Its returned target
       weights become the rebalance scheduled for OPEN(t+1).

This 1-bar lag (decide on close, execute on next open) is the architectural
guarantee against lookahead bias. The strategy never sees a price it could
not have seen in real life.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtest.costs import FeeModel
from backtest.portfolio import Portfolio, Trade
from strategies.base import Strategy, TargetWeights


@dataclass
class BacktestResult:
    equity: pd.DataFrame
    trades: pd.DataFrame
    final_equity: float
    initial_equity: float
    strategy_name: str

    @property
    def total_return(self) -> float:
        return self.final_equity / self.initial_equity - 1.0


def _pivot(data: pd.DataFrame, field: str) -> pd.DataFrame:
    """Long format -> wide: index=timestamp, columns=symbol, values=field."""
    return data.pivot(index="timestamp", columns="symbol", values=field).sort_index()


def _rebalance(
    portfolio: Portfolio,
    target: dict[str, float],
    open_prices: pd.Series,
    ts: pd.Timestamp,
    fees: FeeModel,
) -> None:
    """Place trades to move portfolio to target weights at this bar's open."""
    available = open_prices.dropna()
    invalid = [s for s in target if s not in available.index or available[s] <= 0]
    if invalid:
        return  # skip rebalance if a target symbol has no price today

    weight_sum = sum(target.values())
    if weight_sum > 1.0 + 1e-9:
        raise ValueError(f"target weights sum to {weight_sum:.4f} > 1.0")

    mark_prices = {s: float(available[s]) for s in available.index}
    for s in portfolio.positions:
        if s not in mark_prices:
            raise KeyError(f"holding {s} but no open price on {ts.date()}")
    equity_now = portfolio.value(mark_prices)

    # Bankruptcy guard: if equity has gone non-positive (fees exceeded gains), do
    # not rebalance. Without this, w * negative_equity / price gives negative
    # target shares — the engine would silently start shorting.
    if equity_now <= 0:
        return

    desired_shares = {
        sym: (w * equity_now) / float(available[sym])
        for sym, w in target.items()
    }
    all_symbols = set(portfolio.positions) | set(desired_shares)

    # Sells first, then buys, so we don't run out of cash mid-rebalance.
    for phase_sign in (-1, +1):
        for sym in all_symbols:
            target_n = desired_shares.get(sym, 0.0)
            delta = target_n - portfolio.shares(sym)
            if phase_sign * delta <= 1e-9:
                continue
            price = fees.fill_price(side=phase_sign, ref_price=float(available[sym]))

            if phase_sign == +1:
                # Clamp buys to cash on hand. Reserve the minimum fee upfront so
                # the resulting trade still fits when min-fee dominates pct-fee.
                budget = portfolio.cash - fees.min_per_trade
                if budget <= 0:
                    continue
                max_notional = budget / (1.0 + fees.pct_per_side)
                max_shares = max_notional / price
                delta = min(delta, max_shares)
                if delta <= 1e-9:
                    continue

            notional = abs(delta) * price
            fee = fees.fee(notional)
            if phase_sign == +1 and notional + fee > portfolio.cash + 1e-9:
                continue  # belt-and-braces

            portfolio.apply_trade(Trade(
                timestamp=ts, symbol=sym, shares=delta,
                price=price, fee=fee, notional=notional,
            ))


def run(
    data: pd.DataFrame,
    strategy: Strategy,
    initial_cash: float,
    fees: FeeModel | None = None,
) -> BacktestResult:
    """Run a backtest. Returns equity curve + trades + summary."""
    if fees is None:
        fees = FeeModel()

    required = {"timestamp", "symbol", "open", "close"}
    if not required.issubset(data.columns):
        raise ValueError(f"data missing columns: {required - set(data.columns)}")

    data = data.sort_values("timestamp").reset_index(drop=True)
    ts_series = data["timestamp"]

    opens = _pivot(data, "open")
    closes = _pivot(data, "close")
    timestamps = closes.index

    portfolio = Portfolio(cash=initial_cash)
    pending: TargetWeights = None
    strategy.reset()

    for i, ts in enumerate(timestamps):
        if pending is not None:
            _rebalance(portfolio, pending, opens.loc[ts], ts, fees)
            pending = None

        close_row = closes.loc[ts].dropna()
        mark_prices = {s: float(p) for s, p in close_row.items()}
        for s in portfolio.positions:
            if s not in mark_prices:
                last = closes[s].loc[:ts].dropna()
                if last.empty:
                    raise RuntimeError(f"no close price for held symbol {s}")
                mark_prices[s] = float(last.iloc[-1])
        portfolio.mark(ts, mark_prices)

        if i < len(timestamps) - 1:
            cutoff = ts_series.searchsorted(ts, side="right")
            history = data.iloc[:cutoff]
            target = strategy.on_bar(ts, history)
            if target is not None:
                pending = target

    return BacktestResult(
        equity=portfolio.equity_df(),
        trades=portfolio.trades_df(),
        final_equity=portfolio.equity_curve[-1][1],
        initial_equity=initial_cash,
        strategy_name=strategy.name,
    )
