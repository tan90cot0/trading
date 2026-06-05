"""Walk-forward the multi-factor strategy.

Same walk-forward methodology as walk_forward_xs.py (3y train + 1y test,
yearly rolling), but for the multi-factor strategy (momentum + quality).
Sweeps lookback / skip / top_n combos and selects by training Sharpe.

LIMITATION still applies: fundamental ratios are today's snapshot. Walk-forward
fixes parameter-overfit bias but NOT lookahead bias on the quality factor.
Real point-in-time Sharpe is expected to be ~0.2-0.4 lower.
"""
from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import engine, metrics
from backtest.costs import FeeModel
from config import PROJECT_ROOT
from market_data.fetch import load
from market_data.fundamentals import load_snapshot
from strategies.buy_and_hold import BuyAndHold
from strategies.cross_sectional_momentum import CrossSectionalMomentum
from strategies.multi_factor import MultiFactorStrategy

LOOKBACKS = [63, 126, 189, 252]
SKIPS = [0, 21]
TOP_NS = [5, 10, 15]
TRAIN_YEARS = 3
TEST_YEARS = 1
CAPITAL = 100_000.0
BH_SYMBOL = "NIFTYBEES.NS"


@dataclass
class Combo:
    lookback: int
    skip: int
    top_n: int

    def label(self) -> str:
        return f"lb{self.lookback}_sk{self.skip}_top{self.top_n}"


def sharpe_in_window(eq, start, end):
    seg = eq.loc[(eq.index >= start) & (eq.index < end)]
    if len(seg) < 30:
        return float("nan")
    rets = seg.pct_change().dropna()
    if rets.std(ddof=1) == 0:
        return 0.0
    return float(rets.mean() / rets.std(ddof=1) * np.sqrt(252))


def stitch(selections, equity_by_label, initial):
    pieces, running, last = [], initial, None
    for start, end, label in selections:
        eq = equity_by_label[label]
        seg = eq.loc[(eq.index >= start) & (eq.index < end)]
        if seg.empty:
            continue
        rets = seg.pct_change().fillna(0.0)
        seg_eq = running * (1 + rets).cumprod()
        if last is not None:
            seg_eq = seg_eq[seg_eq.index > last]
            if seg_eq.empty:
                continue
        pieces.append(seg_eq)
        running = float(seg_eq.iloc[-1])
        last = seg_eq.index[-1]
    full = pd.concat(pieces).sort_index()
    return pd.DataFrame({"timestamp": full.index, "equity": full.values})


def run_walk_forward(stocks, universe, build_strategy, fees, label_prefix):
    combos = [Combo(lb, sk, tn) for lb, sk, tn in itertools.product(LOOKBACKS, SKIPS, TOP_NS)]
    print(f"[{label_prefix}] pre-computing {len(combos)} combos...")
    equity_by_label = {}
    for c in combos:
        strat = build_strategy(universe=universe,
                               lookback_days=c.lookback, skip_days=c.skip, top_n=c.top_n)
        result = engine.run(stocks, strat, CAPITAL, fees)
        equity_by_label[c.label()] = result.equity.set_index("timestamp")["equity"].astype(float)

    first_date = min(eq.index.min() for eq in equity_by_label.values())
    last_date = max(eq.index.max() for eq in equity_by_label.values())
    test_starts = pd.date_range(
        start=pd.Timestamp(first_date.year + TRAIN_YEARS, 1, 1),
        end=last_date, freq="YS",
    )
    test_starts = [t for t in test_starts
                   if t + pd.DateOffset(years=TEST_YEARS) <= last_date + pd.Timedelta(days=1)]

    selections = []
    log = []
    for ts in test_starts:
        te = ts + pd.DateOffset(years=TEST_YEARS)
        trs = ts - pd.DateOffset(years=TRAIN_YEARS)
        scored = [(l, sharpe_in_window(eq, trs, ts)) for l, eq in equity_by_label.items()]
        scored = [(l, s) for l, s in scored if not np.isnan(s)]
        scored.sort(key=lambda x: x[1], reverse=True)
        if not scored:
            continue
        best, train_s = scored[0]
        oos = sharpe_in_window(equity_by_label[best], ts, te)
        selections.append((ts, te, best))
        log.append({"test_year": ts.year, "selected": best,
                    "train": round(train_s, 3), "oos": round(oos, 3)})
    oos_eq = stitch(selections, equity_by_label, CAPITAL)
    return oos_eq, pd.DataFrame(log)


def main() -> None:
    stocks = load("stocks_extended_daily")
    etfs = load("etf_daily")
    fundamentals = load_snapshot()
    universe = sorted(stocks["symbol"].unique().tolist())
    fees = FeeModel()

    def make_momentum(universe, lookback_days, skip_days, top_n):
        return CrossSectionalMomentum(universe=universe,
                                      lookback_days=lookback_days,
                                      skip_days=skip_days, top_n=top_n)

    def make_mom_qual(universe, lookback_days, skip_days, top_n):
        return MultiFactorStrategy(
            universe=universe, fundamentals=fundamentals,
            lookback_days=lookback_days, skip_days=skip_days, top_n=top_n,
            weight_momentum=1.0, weight_value=0.0, weight_quality=1.0,
        )

    def make_mom_val_qual(universe, lookback_days, skip_days, top_n):
        return MultiFactorStrategy(
            universe=universe, fundamentals=fundamentals,
            lookback_days=lookback_days, skip_days=skip_days, top_n=top_n,
            weight_momentum=1.0, weight_value=1.0, weight_quality=1.0,
        )

    mom_eq, mom_log = run_walk_forward(stocks, universe, make_momentum, fees, "momentum")
    mq_eq, mq_log = run_walk_forward(stocks, universe, make_mom_qual, fees, "mom+qual")
    mvq_eq, mvq_log = run_walk_forward(stocks, universe, make_mom_val_qual, fees, "mom+val+qual")

    # BH benchmark
    bh = engine.run(etfs, BuyAndHold(BH_SYMBOL), CAPITAL, fees)
    bh_eq = bh.equity.set_index("timestamp")["equity"].astype(float)
    oos_start = max(mom_eq["timestamp"].min(), mq_eq["timestamp"].min(), mvq_eq["timestamp"].min())
    oos_end = min(mom_eq["timestamp"].max(), mq_eq["timestamp"].max(), mvq_eq["timestamp"].max())
    bh_seg = bh_eq.loc[(bh_eq.index >= oos_start) & (bh_eq.index <= oos_end)]
    bh_oos = pd.DataFrame({"timestamp": bh_seg.index,
                            "equity": CAPITAL * (1 + bh_seg.pct_change().fillna(0)).cumprod().values})

    print("\n=== Walk-forward selection logs ===")
    print("Momentum only:")
    print(mom_log.to_string(index=False))
    print("\nMomentum + Quality:")
    print(mq_log.to_string(index=False))
    print("\nMomentum + Value + Quality:")
    print(mvq_log.to_string(index=False))
    print()

    rows = []
    for label, eq in [("Walk-fwd momentum only", mom_eq),
                      ("Walk-fwd mom + quality", mq_eq),
                      ("Walk-fwd mom + val + qual", mvq_eq),
                      ("Buy & hold NIFTYBEES (same span)", bh_oos)]:
        m = metrics.compute(eq, pd.DataFrame(columns=["timestamp"]))
        rows.append((label, m))

    print("=== OOS comparison (₹1L, ~2018-2025) ===")
    print(metrics.format_table(rows))
    print()
    print("⚠️  Multi-factor results include LOOKAHEAD BIAS from using today's")
    print("    fundamental snapshot for all historical dates. True point-in-time")
    print("    Sharpe is expected to be 0.2-0.4 lower than reported.")

    fig, ax = plt.subplots(figsize=(13, 7))
    ax.plot(mom_eq["timestamp"], mom_eq["equity"], label="Walk-fwd momentum only", linewidth=1.5)
    ax.plot(mq_eq["timestamp"], mq_eq["equity"], label="Walk-fwd mom + quality", linewidth=1.5)
    ax.plot(mvq_eq["timestamp"], mvq_eq["equity"], label="Walk-fwd mom + val + qual", linewidth=1.5)
    ax.plot(bh_oos["timestamp"], bh_oos["equity"], label="BH NIFTYBEES", linewidth=1.5, color="gray")
    ax.set_yscale("log")
    ax.set_title(f"Walk-forward OOS: fundamentals vs momentum (₹{CAPITAL:,.0f})")
    ax.set_xlabel("Date"); ax.set_ylabel("Equity (₹)")
    ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)
    out = PROJECT_ROOT / "data" / "reports" / "walk_forward_fundamentals.png"
    fig.tight_layout(); fig.savefig(out, dpi=120)
    print(f"\nSaved plot: {out}")


if __name__ == "__main__":
    main()
