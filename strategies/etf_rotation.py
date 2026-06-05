"""Top-N momentum ETF rotation.

On the first trading day of each month:
  1. Compute trailing returns over `lookback_days` for each candidate symbol.
  2. Rank symbols by return.
  3. Hold the top `top_n` symbols, equal weight.
  4. If a `cash_symbol` is given and a candidate's return is negative, replace
     it with the cash symbol (keep the strategy out of obvious downtrends).

Why this is the right first real strategy:
  - Tiny universe -> hard to overfit
  - Monthly rebalance -> ~12 trades/year -> fees barely matter
  - Long-only -> fits Indian equity-cash venue
  - Cross-sectional momentum has real, well-documented edge in equities
"""
from __future__ import annotations

import pandas as pd

from strategies.base import Strategy, TargetWeights


class ETFRotation(Strategy):
    def __init__(
        self,
        symbols: list[str],
        lookback_days: int = 63,   # ~3 trading months
        top_n: int = 2,
        cash_symbol: str | None = None,
        require_positive_momentum: bool = True,
    ):
        if cash_symbol is not None and cash_symbol not in symbols:
            symbols = [*symbols, cash_symbol]
        self.symbols = symbols
        self.lookback_days = lookback_days
        self.top_n = top_n
        self.cash_symbol = cash_symbol
        self.require_positive_momentum = require_positive_momentum
        self.name = f"etf_rotation_top{top_n}_lb{lookback_days}"
        self._last_rebalance_month: tuple[int, int] | None = None

    def reset(self) -> None:
        self._last_rebalance_month = None

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> TargetWeights:
        # Rebalance once per calendar month, on the first bar of that month.
        ym = (ts.year, ts.month)
        if self._last_rebalance_month == ym:
            return None

        closes = (
            history[history["symbol"].isin(self.symbols)]
            .pivot(index="timestamp", columns="symbol", values="close")
            .sort_index()
        )

        if len(closes) < self.lookback_days + 1:
            return None  # warmup

        recent = closes.iloc[-(self.lookback_days + 1):]
        returns = (recent.iloc[-1] / recent.iloc[0] - 1.0).dropna()
        if returns.empty:
            return None

        candidates = [s for s in returns.index if s != self.cash_symbol]
        ranked = returns.loc[candidates].sort_values(ascending=False)

        picks = list(ranked.head(self.top_n).index)

        if self.require_positive_momentum and self.cash_symbol is not None:
            picks = [s for s in picks if ranked[s] > 0]
            n_to_fill = self.top_n - len(picks)
            if n_to_fill > 0:
                picks.extend([self.cash_symbol] * n_to_fill)

        if not picks:
            picks = [self.cash_symbol] * self.top_n if self.cash_symbol else candidates[:1]

        weight = 1.0 / len(picks)
        target: dict[str, float] = {}
        for s in picks:
            target[s] = target.get(s, 0.0) + weight

        self._last_rebalance_month = ym
        return target
