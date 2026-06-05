"""Buy and hold one symbol forever. Used as the engine's primary sanity check.

If a backtest of this strategy over the full data period does NOT match the
underlying instrument's actual return (within fees), the engine has a bug.
"""
from __future__ import annotations

import pandas as pd

from strategies.base import Strategy, TargetWeights


class BuyAndHold(Strategy):
    def __init__(self, symbol: str):
        self.symbol = symbol
        self.name = f"buy_and_hold_{symbol}"
        self._bought = False

    def reset(self) -> None:
        self._bought = False

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> TargetWeights:
        if self._bought:
            return None
        self._bought = True
        return {self.symbol: 1.0}
