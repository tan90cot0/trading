"""Multi-factor strategy using POINT-IN-TIME fundamentals.

Same factor combination as MultiFactorStrategy (momentum + value + quality)
but queries fundamentals AS THEY WOULD HAVE BEEN KNOWN on the rebalance date.
This eliminates the lookahead bias that contaminated the snapshot-based
version.

Factors at each monthly rebalance (filing_date <= rebalance_date):
  momentum  — trailing return over `lookback_days` (skipping `skip_days`)
  value     — earnings yield = TTM EPS / current price
  quality   — TTM net margin = TTM net income / TTM revenue
              (chosen over ROE because equity only appears in annual filings;
               margin can be computed at every quarter for every company.)

The strategy treats missing factor values as neutral (z-score 0).
"""
from __future__ import annotations

import pandas as pd

from market_data.fundamentals_pit import lookup_as_of
from strategies.base import Strategy, TargetWeights


class MultiFactorPIT(Strategy):
    def __init__(
        self,
        universe: list[str],
        parsed_fundamentals: pd.DataFrame,
        lookback_days: int = 189,
        skip_days: int = 0,
        top_n: int = 5,
        weight_momentum: float = 1.0,
        weight_value: float = 1.0,
        weight_quality: float = 1.0,
        min_universe: int | None = None,
        # Rebalance gating. Two modes:
        #   - "monthly" (default, what we backtested): rebalance once/month, first
        #     trading day of new calendar month.
        #   - "signal_event": rebalance whenever the new top-N picks differ from
        #     last picks by >= signal_change_threshold names, OR more than
        #     max_days_between_rebalances days have passed.
        rebalance_mode: str = "monthly",
        signal_change_threshold: int = 2,
        max_days_between_rebalances: int = 35,
    ):
        if rebalance_mode not in ("monthly", "signal_event"):
            raise ValueError(f"unknown rebalance_mode: {rebalance_mode}")
        self.universe = universe
        self.fundamentals = parsed_fundamentals
        self.lookback_days = lookback_days
        self.skip_days = skip_days
        self.top_n = top_n
        self.w_mom = weight_momentum
        self.w_val = weight_value
        self.w_qual = weight_quality
        self.min_universe = min_universe if min_universe is not None else max(top_n * 3, 30)
        self.rebalance_mode = rebalance_mode
        self.signal_change_threshold = signal_change_threshold
        self.max_days_between_rebalances = max_days_between_rebalances
        suffix = "" if rebalance_mode == "monthly" else f"_evt{signal_change_threshold}"
        self.name = (
            f"mfpit_top{top_n}_lb{lookback_days}_sk{skip_days}"
            f"_w{int(weight_momentum*10)}{int(weight_value*10)}{int(weight_quality*10)}"
            f"{suffix}"
        )
        self._last_rebalance_month: tuple[int, int] | None = None
        self._last_picks: set[str] = set()
        self._last_rebalance_ts: pd.Timestamp | None = None
        # Tiny in-memory cache: (symbol, year, month) -> dict of factors
        self._pit_cache: dict[tuple, dict | None] = {}

    def reset(self) -> None:
        self._last_rebalance_month = None
        self._last_picks = set()
        self._last_rebalance_ts = None
        self._pit_cache.clear()

    def _lookup(self, symbol: str, ts: pd.Timestamp) -> dict | None:
        key = (symbol, ts.year, ts.month)
        if key in self._pit_cache:
            return self._pit_cache[key]
        result = lookup_as_of(self.fundamentals, symbol, ts, prefer_consolidated=True)
        self._pit_cache[key] = result
        return result

    @staticmethod
    def _z(series: pd.Series) -> pd.Series:
        s = series.astype(float)
        valid = s.dropna()
        if len(valid) < 2 or valid.std(ddof=0) == 0:
            return pd.Series(0.0, index=series.index)
        mu, sigma = valid.mean(), valid.std(ddof=0)
        z = (s - mu) / sigma
        return z.fillna(0.0)

    @staticmethod
    def _winsorize(s: pd.Series, lo: float = 0.01, hi: float = 0.99) -> pd.Series:
        if s.dropna().empty:
            return s
        ql, qh = s.quantile([lo, hi])
        return s.clip(lower=ql, upper=qh)

    def on_bar(self, ts: pd.Timestamp, history: pd.DataFrame) -> TargetWeights:
        # Early gating for monthly mode (avoid computing every bar).
        if self.rebalance_mode == "monthly":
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
        valid_syms = list(valid[valid].index)
        if len(valid_syms) < self.min_universe:
            return None

        # Momentum score
        mom_return = window[valid_syms].iloc[-1] / window[valid_syms].iloc[0] - 1.0

        # PIT lookup for value & quality
        latest_prices = closes[valid_syms].iloc[-1]
        value_series = pd.Series(index=valid_syms, dtype=float)
        quality_series = pd.Series(index=valid_syms, dtype=float)
        for sym in valid_syms:
            pit = self._lookup(sym, ts)
            if pit is None:
                continue
            ttm_eps = pit.get("ttm_eps")
            price = latest_prices.get(sym)
            if ttm_eps is not None and price and price > 0:
                value_series[sym] = ttm_eps / price  # earnings yield
            net_margin = pit.get("ttm_net_margin")
            if net_margin is not None:
                quality_series[sym] = net_margin

        z_mom = self._z(self._winsorize(mom_return))
        z_val = self._z(self._winsorize(value_series))
        z_qual = self._z(self._winsorize(quality_series))

        composite = (
            self.w_mom * z_mom
            + self.w_val * z_val
            + self.w_qual * z_qual
        )

        picks = composite.nlargest(self.top_n).index.tolist()
        pick_set = set(picks)
        weight = 1.0 / len(picks)
        target = {s: weight for s in picks}

        if self.rebalance_mode == "monthly":
            self._last_rebalance_month = (ts.year, ts.month)
            self._last_picks = pick_set
            self._last_rebalance_ts = ts
            return target

        # signal_event mode: rebalance if >= signal_change_threshold new names
        # entered the top-N (equivalent to that many old names dropped out),
        # OR it's been > max_days_between_rebalances days. Both sides of the
        # symmetric difference are the same size for sets of equal cardinality,
        # so counting one side is sufficient.
        new_entries = len(pick_set - self._last_picks)
        days_since = (
            (ts - self._last_rebalance_ts).days if self._last_rebalance_ts is not None else 10**9
        )
        if (
            self._last_rebalance_ts is None
            or new_entries >= self.signal_change_threshold
            or days_since >= self.max_days_between_rebalances
        ):
            self._last_picks = pick_set
            self._last_rebalance_ts = ts
            return target
        return None
