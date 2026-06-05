"""Portfolio: cash, share positions, equity curve."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Trade:
    timestamp: pd.Timestamp
    symbol: str
    shares: float       # signed: + buy, - sell
    price: float
    fee: float
    notional: float     # shares * price (unsigned)


@dataclass
class Portfolio:
    cash: float
    positions: dict[str, float] = field(default_factory=dict)  # symbol -> shares
    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[tuple[pd.Timestamp, float]] = field(default_factory=list)

    def shares(self, symbol: str) -> float:
        return self.positions.get(symbol, 0.0)

    def value(self, prices: dict[str, float]) -> float:
        """Total equity = cash + sum(shares * mark price)."""
        equity = self.cash
        for sym, n in self.positions.items():
            if n == 0:
                continue
            if sym not in prices:
                raise KeyError(f"no mark price for held symbol {sym}")
            equity += n * prices[sym]
        return equity

    def weights(self, prices: dict[str, float]) -> dict[str, float]:
        """Current weights by symbol relative to total equity."""
        total = self.value(prices)
        if total <= 0:
            return {}
        return {
            sym: (n * prices[sym]) / total
            for sym, n in self.positions.items()
            if n != 0 and sym in prices
        }

    def apply_trade(self, trade: Trade) -> None:
        """Mutate cash and positions by a fill. Fees are charged in cash."""
        self.cash -= trade.shares * trade.price
        self.cash -= trade.fee
        self.positions[trade.symbol] = self.shares(trade.symbol) + trade.shares
        if abs(self.positions[trade.symbol]) < 1e-9:
            self.positions.pop(trade.symbol, None)
        self.trades.append(trade)

    def mark(self, ts: pd.Timestamp, prices: dict[str, float]) -> float:
        """Record equity at ts. Returns the value."""
        v = self.value(prices)
        self.equity_curve.append((ts, v))
        return v

    def equity_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.equity_curve, columns=["timestamp", "equity"])

    def trades_df(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame(
                columns=["timestamp", "symbol", "shares", "price", "fee", "notional"]
            )
        return pd.DataFrame([t.__dict__ for t in self.trades])
