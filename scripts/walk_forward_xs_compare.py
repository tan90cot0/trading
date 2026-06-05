"""Compare walk-forward XS momentum on two universes:
  (A) Today's Nifty 100  -> survivorship-biased, our earlier result.
  (B) Extended           -> adds ~25 stocks that fell out of the Nifty 100
                            (mostly losers). Less biased.

If (B) is roughly comparable to (A), the strategy's edge is real and not just
an artifact of cherry-picked survivors. If (B) crashes, bias was doing the work.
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
from strategies.buy_and_hold import BuyAndHold
from strategies.cross_sectional_momentum import CrossSectionalMomentum

LOOKBACKS = [63, 126, 189, 252]
SKIPS = [0, 21]
TOP_NS = [5, 10, 15, 20]
TRAIN_YEARS = 3
TEST_YEARS = 1
CAPITAL = 100_000.0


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


def sharpe_in_window(equity, start, end):
    seg = equity.loc[(equity.index >= start) & (equity.index < end)]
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


def run_walk_forward(stocks_df: pd.DataFrame, label: str) -> tuple[pd.DataFrame, metrics.Metrics, list[dict]]:
    universe = sorted(stocks_df["symbol"].unique().tolist())
    fees = FeeModel()
    combos = [Combo(lb, sk, tn) for lb, sk, tn in itertools.product(LOOKBACKS, SKIPS, TOP_NS)]

    print(f"[{label}] {len(universe)} symbols, precomputing {len(combos)} combos...")
    equity_by_label: dict[str, pd.Series] = {}
    for c in combos:
        result = engine.run(stocks_df, c.make(universe), CAPITAL, fees)
        equity_by_label[c.label()] = result.equity.set_index("timestamp")["equity"].astype(float)

    first_date = min(eq.index.min() for eq in equity_by_label.values())
    last_date = max(eq.index.max() for eq in equity_by_label.values())

    test_year_starts = pd.date_range(
        start=pd.Timestamp(first_date.year + TRAIN_YEARS, 1, 1),
        end=last_date, freq="YS",
    )
    test_year_starts = [t for t in test_year_starts
                        if t + pd.DateOffset(years=TEST_YEARS) <= last_date + pd.Timedelta(days=1)]

    selections, log = [], []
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
        best_label, train_s = scored[0]
        oos_s = sharpe_in_window(equity_by_label[best_label], test_start, test_end)
        selections.append((test_start, test_end, best_label))
        log.append({"test_year": test_start.year, "selected": best_label,
                    "train_sharpe": round(train_s, 3), "oos_sharpe": round(oos_s, 3)})

    oos_eq = stitch(selections, equity_by_label, CAPITAL)
    oos_m = metrics.compute(oos_eq, pd.DataFrame(columns=["timestamp"]))
    return oos_eq, oos_m, log


def main() -> None:
    biased = load("stocks_daily")
    extended = load("stocks_extended_daily")
    etfs = load("etf_daily")
    fees = FeeModel()

    bh_full = engine.run(etfs, BuyAndHold("NIFTYBEES.NS"), CAPITAL, fees)
    bh_eq = bh_full.equity.set_index("timestamp")["equity"].astype(float)

    eq_b, m_b, log_b = run_walk_forward(biased, "biased")
    eq_e, m_e, log_e = run_walk_forward(extended, "extended")

    # Compare OOS Sharpe per year
    log_b_df = pd.DataFrame(log_b).set_index("test_year")
    log_e_df = pd.DataFrame(log_e).set_index("test_year")
    side = pd.DataFrame({
        "biased_selected":   log_b_df["selected"],
        "biased_oos_sharpe": log_b_df["oos_sharpe"],
        "extended_selected": log_e_df["selected"],
        "ext_oos_sharpe":    log_e_df["oos_sharpe"],
    })
    print("=== Per-year OOS Sharpe: biased vs extended ===")
    print(side.to_string())
    print()

    # BH benchmark over same OOS span
    oos_start = max(eq_b["timestamp"].min(), eq_e["timestamp"].min())
    oos_end = min(eq_b["timestamp"].max(), eq_e["timestamp"].max())
    bh_seg = bh_eq.loc[(bh_eq.index >= oos_start) & (bh_eq.index <= oos_end)]
    bh_oos = pd.DataFrame({
        "timestamp": bh_seg.index,
        "equity": CAPITAL * (1 + bh_seg.pct_change().fillna(0)).cumprod().values,
    })
    bh_m = metrics.compute(bh_oos, pd.DataFrame(columns=["timestamp"]))

    print("=== OOS comparison (₹1L capital, 2018–2025) ===")
    print(metrics.format_table([
        ("Walk-forward XS momentum, BIASED universe",   m_b),
        ("Walk-forward XS momentum, EXTENDED universe", m_e),
        ("Buy & hold NIFTYBEES (same span)",            bh_m),
    ]))
    print()

    # Plot
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.plot(eq_b["timestamp"], eq_b["equity"], label=f"XS momentum, biased ({len(biased['symbol'].unique())} symbols)", linewidth=1.5)
    ax.plot(eq_e["timestamp"], eq_e["equity"], label=f"XS momentum, extended ({len(extended['symbol'].unique())} symbols)", linewidth=1.5)
    ax.plot(bh_oos["timestamp"], bh_oos["equity"], label="Buy & hold NIFTYBEES", linewidth=1.5, color="gray")
    ax.set_yscale("log")
    ax.set_title(f"Survivorship-bias check: same strategy, two universes (₹{CAPITAL:,.0f} OOS)")
    ax.set_xlabel("Date"); ax.set_ylabel("Equity (₹)")
    ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)

    out = PROJECT_ROOT / "data" / "reports" / "walk_forward_bias_compare.png"
    fig.tight_layout(); fig.savefig(out, dpi=120)
    print(f"Saved plot: {out}")


if __name__ == "__main__":
    main()
