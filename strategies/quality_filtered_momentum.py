"""Quality-filtered momentum.

Identical to CrossSectionalMomentum, but the eligible universe is
pre-filtered each month to stocks meeting quality thresholds (positive ROE,
operating margin above a minimum, debt/equity below a ceiling). Stocks
missing the relevant ratio are excluded.

This is the simpler, more interpretable cousin of MultiFactorStrategy:
"only buy momentum among the quality companies."

LIMITATION: same as MultiFactor — fundamentals are today's snapshot,
applied to all historical dates. Lookahead-biased.
"""
from __future__ import annotations

import pandas as pd

from strategies.base import Strategy, TargetWeights


class QualityFilteredMomentum(Strategy):
    def __init__(
        self,
        universe: list[str],
        fundamentals: pd.DataFrame,
        lookback_days: int = 189,
        skip_days: int = 0,
        top_n: int = 5,
        min_roe: float | None = 0.10,            # ROE >= 10%
        min_operating_margin: float | None = 0.05,  # operating margin >= 5%
        max_debt_to_equity: float | None = 150.0,   # D/E <= 150% (banks have high D/E)
        min_universe: int | None = None,
    ):
        self.fundamentals = fundamentals.set_index("symbol")
        self.lookback_days = lookback_days
        self.skip_days = skip_days
        self.top_n = top_n
        self.min_roe = min_roe
        self.min_op_margin = min_operating_margin
        self.max_de = max_debt_to_equity
        self.min_universe = min_universe if min_universe is not None else max(top_n * 3, 20)

        self.universe = self._filter(universe)
        self.name = (
            f"qfmom_top{top_n}_lb{lookback_days}_sk{skip_days}"
            f"_roe{int((min_roe or 0)*100)}_om{int((min_operating_margin or 0)*100)}"
        )
        self._last_rebalance_month: tuple[int, int] | None = None

    def _filter(self, universe: list[str]) -> list[str]:
        """Apply quality thresholds. Stocks missing required fields are dropped."""
        kept = []
        for s in universe:
            if s not in self.fundamentals.index:
                continue
            row = self.fundamentals.loc[s]
            if self.min_roe is not None:
                roe = row.get("returnOnEquity")
                if roe is None or pd.isna(roe) or roe < self.min_roe:
                    continue
            if self.min_op_margin is not None:
                om = row.get("operatingMargins")
                if om is None or pd.isna(om) or om < self.min_op_margin:
                    continue
            if self.max_de is not None:
                de = row.get("debtToEquity")
                # Missing D/E: KEEP (banks have D/E reported as None but are legitimate).
                if de is not None and not pd.isna(de) and de > self.max_de:
                    continue
            kept.append(s)
        return kept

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

        returns = window[valid_syms].iloc[-1] / window[valid_syms].iloc[0] - 1.0
        picks = returns.nlargest(self.top_n).index.tolist()
        weight = 1.0 / len(picks)
        target = {s: weight for s in picks}

        self._last_rebalance_month = ym
        return target
