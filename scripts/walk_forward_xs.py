"""Walk-forward validation for cross-sectional momentum on Indian stocks.

Same honest test as walk_forward.py but for the wider universe.
Runs at ₹1L capital — below that, fees dominate and the strategy is infeasible
regardless of signal quality (see scripts/run_xs_momentum.py).

A note on bias: the universe is today's Nifty-100-ish list. Stocks that fell
out over the past decade (mostly losers) are missing. Reported OOS performance
is therefore an UPPER BOUND on what would have been achievable. If the strategy
fails to beat buy-and-hold even with this bias, it definitely doesn't have edge.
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
from config import NIFTY_100_UNIVERSE, PROJECT_ROOT
from market_data.fetch import load
from strategies.buy_and_hold import BuyAndHold
from strategies.cross_sectional_momentum import CrossSectionalMomentum

LOOKBACKS = [63, 126, 189, 252]
SKIPS = [0, 21]
TOP_NS = [5, 10, 15, 20]
TRAIN_YEARS = 3
TEST_YEARS = 1
CAPITAL = 100_000.0  # ₹1L — below this, fees collapse the strategy regardless


@dataclass
class Combo:
    lookback: int
    skip: int
    top_n: int

    def label(self) -> str:
        return f"lb{self.lookback}_sk{self.skip}_top{self.top_n}"

    def make(self, universe: list[str]) -> CrossSectionalMomentum:
        return CrossSectionalMomentum(
            universe=universe,
            lookback_days=self.lookback,
            skip_days=self.skip,
            top_n=self.top_n,
        )


def sharpe_in_window(equity: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float:
    seg = equity.loc[(equity.index >= start) & (equity.index < end)]
    if len(seg) < 30:
        return float("nan")
    rets = seg.pct_change().dropna()
    if rets.std(ddof=1) == 0:
        return 0.0
    return float(rets.mean() / rets.std(ddof=1) * np.sqrt(252))


def stitch_oos(selections, equity_by_label, initial):
    pieces = []
    running = initial
    last_index = None
    for test_start, test_end, label in selections:
        eq = equity_by_label[label]
        seg = eq.loc[(eq.index >= test_start) & (eq.index < test_end)]
        if seg.empty:
            continue
        rets = seg.pct_change().fillna(0.0)
        seg_eq = running * (1 + rets).cumprod()
        if last_index is not None:
            seg_eq = seg_eq[seg_eq.index > last_index]
            if seg_eq.empty:
                continue
        pieces.append(seg_eq)
        running = float(seg_eq.iloc[-1])
        last_index = seg_eq.index[-1]
    full = pd.concat(pieces).sort_index()
    return pd.DataFrame({"timestamp": full.index, "equity": full.values})


def main() -> None:
    stocks = load("stocks_daily")
    etfs = load("etf_daily")
    universe = sorted(stocks["symbol"].unique().tolist())
    fees = FeeModel()

    combos = [Combo(lb, sk, tn) for lb, sk, tn in itertools.product(LOOKBACKS, SKIPS, TOP_NS)]
    print(f"Pre-computing equity curves for {len(combos)} combos at ₹{CAPITAL:,.0f}...")
    equity_by_label: dict[str, pd.Series] = {}
    for i, c in enumerate(combos, start=1):
        result = engine.run(stocks, c.make(universe), CAPITAL, fees)
        equity_by_label[c.label()] = result.equity.set_index("timestamp")["equity"].astype(float)
        if i % 8 == 0 or i == len(combos):
            print(f"  [{i}/{len(combos)}] {c.label()}")
    print()

    first_date = min(eq.index.min() for eq in equity_by_label.values())
    last_date = max(eq.index.max() for eq in equity_by_label.values())

    # === In-sample sweep summary (sanity check that some configs have edge) ===
    bh_full = engine.run(etfs, BuyAndHold("NIFTYBEES.NS"), CAPITAL, fees)
    bh_m_full = metrics.compute(bh_full.equity, bh_full.trades)
    print("=== In-sample (full data, ₹1L) ===")
    print(f"BH NIFTYBEES baseline: CAGR {bh_m_full.cagr*100:+.2f}%, Sharpe {bh_m_full.sharpe:.3f}\n")
    is_rows = []
    for label, eq in equity_by_label.items():
        is_rows.append((label, sharpe_in_window(eq, first_date, last_date)))
    is_df = pd.DataFrame(is_rows, columns=["combo", "sharpe"]).sort_values("sharpe", ascending=False)
    print(f"In-sample Sharpe: median {is_df['sharpe'].median():.3f}, "
          f"max {is_df['sharpe'].max():.3f}, "
          f"% > BH ({bh_m_full.sharpe:.2f}): {(is_df['sharpe'] > bh_m_full.sharpe).mean()*100:.0f}%")
    print("Top 5 in-sample:")
    print(is_df.head(5).to_string(index=False))
    print()

    # === Walk-forward ===
    test_year_starts = pd.date_range(
        start=pd.Timestamp(first_date.year + TRAIN_YEARS, 1, 1),
        end=last_date, freq="YS",
    )
    test_year_starts = [t for t in test_year_starts
                        if t + pd.DateOffset(years=TEST_YEARS) <= last_date + pd.Timedelta(days=1)]
    print(f"Test windows ({TEST_YEARS}y each, preceded by {TRAIN_YEARS}y train): {len(test_year_starts)}\n")

    selections = []
    log = []
    for test_start in test_year_starts:
        test_end = test_start + pd.DateOffset(years=TEST_YEARS)
        train_start = test_start - pd.DateOffset(years=TRAIN_YEARS)
        train_end = test_start
        scored = [(l, sharpe_in_window(eq, train_start, train_end))
                  for l, eq in equity_by_label.items()]
        scored = [(l, s) for l, s in scored if not np.isnan(s)]
        scored.sort(key=lambda x: x[1], reverse=True)
        if not scored:
            continue
        best_label, best_train = scored[0]
        oos = sharpe_in_window(equity_by_label[best_label], test_start, test_end)
        selections.append((test_start, test_end, best_label))
        log.append({"test_year": test_start.year, "selected": best_label,
                    "train_sharpe": round(best_train, 3), "oos_sharpe": round(oos, 3)})

    print("=== Walk-forward selection log ===")
    print(pd.DataFrame(log).to_string(index=False))
    print()

    oos_eq = stitch_oos(selections, equity_by_label, CAPITAL)
    oos_m = metrics.compute(oos_eq, pd.DataFrame(columns=["timestamp"]))

    bh_eq_full = bh_full.equity.set_index("timestamp")["equity"].astype(float)
    oos_start = oos_eq["timestamp"].min()
    oos_end = oos_eq["timestamp"].max()
    bh_seg = bh_eq_full.loc[(bh_eq_full.index >= oos_start) & (bh_eq_full.index <= oos_end)]
    bh_oos = pd.DataFrame({
        "timestamp": bh_seg.index,
        "equity": CAPITAL * (1 + bh_seg.pct_change().fillna(0)).cumprod().values,
    })
    bh_oos_m = metrics.compute(bh_oos, pd.DataFrame(columns=["timestamp"]))

    print("=== OOS comparison (₹1L capital) ===")
    print(metrics.format_table([
        ("Walk-forward XS momentum (OOS)", oos_m),
        ("Buy & hold NIFTYBEES (same span)", bh_oos_m),
    ]))
    print(f"\nOOS span: {oos_start.date()} -> {oos_end.date()}")

    fig, ax = plt.subplots(figsize=(13, 7))
    ax.plot(oos_eq["timestamp"], oos_eq["equity"], label="Walk-forward XS momentum (OOS)", linewidth=1.5)
    ax.plot(bh_oos["timestamp"], bh_oos["equity"], label="Buy & hold NIFTYBEES", linewidth=1.5)
    for ts, _, _ in selections:
        ax.axvline(ts, color="gray", linestyle=":", alpha=0.3)
    ax.set_yscale("log")
    ax.set_title(f"Walk-forward OOS at ₹{CAPITAL:,.0f} capital (XS momentum on Nifty 100-ish)")
    ax.set_xlabel("Date"); ax.set_ylabel("Equity (₹)")
    ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)
    out = PROJECT_ROOT / "data" / "reports" / "walk_forward_xs_momentum.png"
    fig.tight_layout(); fig.savefig(out, dpi=120)
    print(f"Saved plot: {out}")


if __name__ == "__main__":
    main()
