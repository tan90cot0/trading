"""Cross-sectional momentum on a stock universe.

On the first trading day of each month:
  1. For each stock with at least `lookback_days + skip_days + 1` history,
     compute trailing return over [t - lookback - skip, t - skip].
  2. Rank stocks by that return.
  3. Hold the top `top_n` equal-weighted.
  4. If `min_universe` candidates aren't available (warmup, missing data),
     skip the rebalance and hold.

skip_days is the "skip-one-month" trick from the academic literature: short-term
reversal (last month) often dominates momentum, so dropping the most recent
~21 days improves the signal.
"""
from __future__ import annotations

import pandas as pd

from strategies.base import Strategy, TargetWeights


class CrossSectionalMomentum(Strategy):
    def __init__(
        self,
        universe: list[str],
        lookback_days: int = 126,
        skip_days: int = 21,
        top_n: int = 10,
        min_universe: int | None = None,
    ):
        self.universe = universe
        self.lookback_days = lookback_days
        self.skip_days = skip_days
        self.top_n = top_n
        self.min_universe = min_universe if min_universe is not None else max(top_n * 3, 30)
        self.name = f"xs_mom_top{top_n}_lb{lookback_days}_skip{skip_days}"
        self._last_rebalance_month: tuple[int, int] | None = None

    def reset(self) -> None:
        self._last_rebalance_month = None

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> TargetWeights:
        ym = (ts.year, ts.month)
        if self._last_rebalance_month == ym:
            return None

        univ = history[history["symbol"].isin(self.universe)]
        if univ.empty:
            return None

        closes = univ.pivot(index="timestamp", columns="symbol", values="close").sort_index()

        needed = self.lookback_days + self.skip_days + 1
        if len(closes) < needed:
            return None

        # Window: skip the last `skip_days` then look back `lookback_days`.
        end_idx = len(closes) - 1 - self.skip_days
        start_idx = end_idx - self.lookback_days
        if start_idx < 0:
            return None

        window = closes.iloc[start_idx:end_idx + 1]
        # Only consider symbols with valid prices at both window endpoints AND today
        # (we need today's price to size the rebalance).
        valid = (
            window.iloc[0].notna()
            & window.iloc[-1].notna()
            & closes.iloc[-1].notna()
            & (window.iloc[0] > 0)
        )
        valid_syms = valid[valid].index
        if len(valid_syms) < self.min_universe:
            return None

        returns = (window[valid_syms].iloc[-1] / window[valid_syms].iloc[0] - 1.0)

        picks = returns.nlargest(self.top_n).index.tolist()
        weight = 1.0 / len(picks)
        target = {s: weight for s in picks}

        self._last_rebalance_month = ym
        return target
