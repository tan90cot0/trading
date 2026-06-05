"""Fixed-mix of cross-sectional momentum picks + a buy-and-hold anchor.

Each month, allocate `bh_weight` to `bh_symbol` (typically NIFTYBEES) and the
remainder equal-weighted across the top-N momentum picks from `universe`.

The point: pure momentum at the parameter sweet spot beats BH on absolute
return (+8 pp CAGR) but loses on risk-adjusted return (Sharpe 0.86 vs 0.92).
Blending with BH should let us keep some of the alpha while lowering vol.
"""
from __future__ import annotations

import pandas as pd

from strategies.base import Strategy, TargetWeights


class MomentumPlusBH(Strategy):
    def __init__(
        self,
        universe: list[str],
        bh_symbol: str,
        bh_weight: float,
        lookback_days: int = 189,
        skip_days: int = 0,
        top_n: int = 5,
        min_universe: int | None = None,
    ):
        if not (0.0 <= bh_weight <= 1.0):
            raise ValueError(f"bh_weight must be in [0,1], got {bh_weight}")
        self.universe = [s for s in universe if s != bh_symbol]
        self.bh_symbol = bh_symbol
        self.bh_weight = bh_weight
        self.lookback_days = lookback_days
        self.skip_days = skip_days
        self.top_n = top_n
        self.min_universe = min_universe if min_universe is not None else max(top_n * 3, 30)
        self.name = f"mom+bh{int(bh_weight*100)}_top{top_n}_lb{lookback_days}_sk{skip_days}"
        self._last_rebalance_month: tuple[int, int] | None = None

    def reset(self) -> None:
        self._last_rebalance_month = None

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> TargetWeights:
        ym = (ts.year, ts.month)
        if self._last_rebalance_month == ym:
            return None

        univ_history = history[history["symbol"].isin(self.universe)]
        if univ_history.empty:
            return None

        closes = univ_history.pivot(index="timestamp", columns="symbol", values="close").sort_index()

        needed = self.lookback_days + self.skip_days + 1
        if len(closes) < needed:
            return None

        end_idx = len(closes) - 1 - self.skip_days
        start_idx = end_idx - self.lookback_days
        if start_idx < 0:
            return None

        window = closes.iloc[start_idx:end_idx + 1]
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

        mom_weight = 1.0 - self.bh_weight
        per_pick = mom_weight / len(picks) if picks else 0.0

        target: dict[str, float] = {s: per_pick for s in picks}
        if self.bh_weight > 0:
            target[self.bh_symbol] = target.get(self.bh_symbol, 0.0) + self.bh_weight

        self._last_rebalance_month = ym
        return target
