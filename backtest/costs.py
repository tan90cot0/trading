"""Trading cost model: brokerage, taxes, slippage.

Calibrated for Dhan Indian equity delivery as a starting point. Numbers are
deliberately on the conservative side so backtests don't flatter strategies.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeeModel:
    pct_per_side: float = 0.0005      # 0.05% (covers brokerage + STT + GST + exchange + stamp avg)
    min_per_trade: float = 20.0       # ₹20 minimum per trade (Dhan)
    slippage_pct: float = 0.0005      # 0.05% adverse fill vs reference price

    def fee(self, notional: float) -> float:
        if notional <= 0:
            return 0.0
        return max(self.pct_per_side * notional, self.min_per_trade)

    def fill_price(self, side: int, ref_price: float) -> float:
        """side=+1 buy (price goes up), side=-1 sell (price goes down)."""
        return ref_price * (1 + side * self.slippage_pct)


ZERO_COST = FeeModel(pct_per_side=0.0, min_per_trade=0.0, slippage_pct=0.0)
