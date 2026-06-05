"""Random allocation strategy. Used as a control / sanity check.

Each rebalance picks a random allocation across symbols. Over many seeds,
expected P&L with zero fees should be approximately 0% above the underlying
mean drift, and with realistic fees should be slightly *negative*.

If random strategies show clearly positive expectancy, the engine has lookahead
bias. If they crush the buy-and-hold baseline, something is wrong.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies.base import Strategy, TargetWeights


class RandomWalk(Strategy):
    def __init__(
        self,
        symbols: list[str],
        seed: int = 42,
        rebalance_every: int = 21,  # ~monthly on daily bars
    ):
        self.symbols = symbols
        self.seed = seed
        self.rebalance_every = rebalance_every
        self.name = f"random_walk_seed{seed}"
        self._rng: np.random.Generator | None = None
        self._bar_count = 0

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self._bar_count = 0

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> TargetWeights:
        self._bar_count += 1
        if self._bar_count % self.rebalance_every != 0:
            return None

        assert self._rng is not None
        # Dirichlet draws weights that sum to 1; alpha=1 gives uniform on the simplex.
        weights = self._rng.dirichlet(alpha=np.ones(len(self.symbols)))
        return dict(zip(self.symbols, weights.tolist()))
