"""Strategy interface.

A strategy receives history up to time t and returns target portfolio weights
to apply at the *next* bar's open. This 1-bar lag is the architectural
guarantee against lookahead bias: the engine never lets a strategy act on a
price the strategy has already seen.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

# A target weights dict maps symbol -> fraction of total equity in [0, 1].
# Sum across symbols must be <= 1.0; the remainder is held as cash.
# Returning None means "no change — hold whatever you currently hold".
TargetWeights = dict[str, float] | None


class Strategy(ABC):
    """Base class for all strategies."""

    name: str = "unnamed"

    @abstractmethod
    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> TargetWeights:
        """Decide target weights given history through and including ts.

        Args:
            ts: current bar's timestamp (the strategy has just seen close-of-ts).
            history: long-format OHLCV with rows where timestamp <= ts only.

        Returns:
            dict {symbol: weight} for the *next* bar's open, or None to hold.
        """
        ...

    def reset(self) -> None:
        """Override if the strategy holds internal state across runs."""
        return None
