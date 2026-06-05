"""Multi-factor strategy: momentum + value + quality, combined by z-score.

Process per monthly rebalance:
  1. For each stock in the universe, compute factor scores:
       - Momentum: trailing return over `lookback_days` (skipping last `skip_days`)
       - Value:    earnings yield (1 / trailing P/E)
       - Quality:  return on equity (ROE)
  2. Cross-sectional z-score each factor (mean 0, std 1) so they're comparable.
  3. Composite = w_mom * z_mom + w_val * z_val + w_qual * z_qual
  4. Pick top `top_n` by composite, equal-weighted.

LIMITATION:
  Fundamentals are TODAY's snapshot. We apply them to ALL historical dates.
  This is lookahead-biased (favors stocks that ARE quality NOW). Real testing
  needs point-in-time fundamentals; we'll invest in that if these results
  show fundamentals add value directionally.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from strategies.base import Strategy, TargetWeights


class MultiFactorStrategy(Strategy):
    def __init__(
        self,
        universe: list[str],
        fundamentals: pd.DataFrame,
        lookback_days: int = 189,
        skip_days: int = 0,
        top_n: int = 5,
        weight_momentum: float = 1.0,
        weight_value: float = 1.0,
        weight_quality: float = 1.0,
        value_field: str = "earnings_yield",
        quality_field: str = "returnOnEquity",
        min_universe: int | None = None,
    ):
        self.universe = universe
        self.lookback_days = lookback_days
        self.skip_days = skip_days
        self.top_n = top_n
        self.w_mom = weight_momentum
        self.w_val = weight_value
        self.w_qual = weight_quality
        self.value_field = value_field
        self.quality_field = quality_field
        self.min_universe = min_universe if min_universe is not None else max(top_n * 3, 30)

        f = fundamentals.set_index("symbol")
        self._value = f[value_field].astype(float) if value_field in f else pd.Series(dtype=float)
        self._quality = f[quality_field].astype(float) if quality_field in f else pd.Series(dtype=float)

        self.name = (
            f"mf_top{top_n}_lb{lookback_days}_sk{skip_days}"
            f"_w{int(weight_momentum*10)}{int(weight_value*10)}{int(weight_quality*10)}"
        )
        self._last_rebalance_month: tuple[int, int] | None = None

    def reset(self) -> None:
        self._last_rebalance_month = None

    @staticmethod
    def _z(series: pd.Series) -> pd.Series:
        """Cross-sectional z-score, robust to missing values (set them to 0 = neutral)."""
        s = series.astype(float)
        valid = s.dropna()
        if len(valid) < 2 or valid.std(ddof=0) == 0:
            return pd.Series(0.0, index=series.index)
        mu, sigma = valid.mean(), valid.std(ddof=0)
        z = (s - mu) / sigma
        return z.fillna(0.0)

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

        mom_return = window[valid_syms].iloc[-1] / window[valid_syms].iloc[0] - 1.0

        val = self._value.reindex(valid_syms)
        qual = self._quality.reindex(valid_syms)

        # Winsorize outliers: clip at 1st/99th percentile of each factor before z-scoring,
        # so a single extreme value doesn't crush the rest of the distribution.
        def winsorize(s, lo=0.01, hi=0.99):
            if s.dropna().empty:
                return s
            ql, qh = s.quantile([lo, hi])
            return s.clip(lower=ql, upper=qh)

        z_mom = self._z(winsorize(mom_return))
        z_val = self._z(winsorize(val))
        z_qual = self._z(winsorize(qual))

        composite = (
            self.w_mom * z_mom
            + self.w_val * z_val
            + self.w_qual * z_qual
        )

        picks = composite.nlargest(self.top_n).index.tolist()
        weight = 1.0 / len(picks)
        target = {s: weight for s in picks}

        self._last_rebalance_month = ym
        return target
