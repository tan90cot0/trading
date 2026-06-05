"""Walk-forward validation for ETF rotation.

The parameter sweep showed that *some* configurations beat buy-and-hold over
the full sample. That alone doesn't prove edge — we picked the parameters
knowing the answer. Walk-forward is the honest test: pick the best parameters
using only PAST data, then measure performance on the NEXT (unseen) period.

Procedure:
    For each test year T:
      1. Train window  = (T-3 years, T)        # 3 years immediately before T
      2. On train, pick the parameter combo with the best train-Sharpe
      3. Apply that combo's *test-window equity* as the OOS return for year T
    Concatenate test years into a single OOS equity curve.
    Compare to buy-and-hold of NIFTYBEES over the same OOS period.

Key invariant: the parameters used in test year T are chosen using only data
from before T. No peeking.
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
from config import ETF_UNIVERSE, INITIAL_CAPITAL_INR, PROJECT_ROOT
from market_data.fetch import load
from strategies.buy_and_hold import BuyAndHold
from strategies.etf_rotation import ETFRotation

LOOKBACKS = [21, 42, 63, 84, 126, 189, 252]
TOP_NS = [1, 2, 3]
MOM_FILTERS = [True, False]
CASH_SYMBOL = "LIQUIDBEES.NS"

TRAIN_YEARS = 3
TEST_YEARS = 1


@dataclass
class Combo:
    lookback: int
    top_n: int
    mom_filter: bool

    def make(self) -> ETFRotation:
        return ETFRotation(
            symbols=ETF_UNIVERSE,
            lookback_days=self.lookback,
            top_n=self.top_n,
            cash_symbol=CASH_SYMBOL if self.mom_filter else None,
            require_positive_momentum=self.mom_filter,
        )

    def label(self) -> str:
        m = "mom" if self.mom_filter else "raw"
        return f"lb{self.lookback}_top{self.top_n}_{m}"


def precompute_equity(data: pd.DataFrame, combos: list[Combo], fees: FeeModel) -> dict[str, pd.Series]:
    """Run each combo over the full data once. Returns {label: equity series indexed by date}."""
    out: dict[str, pd.Series] = {}
    for c in combos:
        result = engine.run(data, c.make(), INITIAL_CAPITAL_INR, fees)
        eq = result.equity.set_index("timestamp")["equity"].astype(float)
        out[c.label()] = eq
    return out


def sharpe_in_window(equity: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> float:
    seg = equity.loc[(equity.index >= start) & (equity.index < end)]
    if len(seg) < 30:
        return float("nan")
    rets = seg.pct_change().dropna()
    if rets.std(ddof=1) == 0:
        return 0.0
    return float(rets.mean() / rets.std(ddof=1) * np.sqrt(252))


def stitch_oos(
    selected: list[tuple[pd.Timestamp, pd.Timestamp, str]],
    equity_by_label: dict[str, pd.Series],
    initial: float,
) -> pd.DataFrame:
    """Build a single OOS equity series from per-window selections."""
    pieces: list[pd.Series] = []
    running = initial
    last_index = None
    for test_start, test_end, label in selected:
        eq = equity_by_label[label]
        seg = eq.loc[(eq.index >= test_start) & (eq.index < test_end)]
        if seg.empty:
            continue
        seg_returns = seg.pct_change().fillna(0.0)
        # rebuild segment starting at `running`
        seg_equity = running * (1 + seg_returns).cumprod()
        # avoid duplicate index across segments
        if last_index is not None:
            seg_equity = seg_equity[seg_equity.index > last_index]
            if seg_equity.empty:
                continue
        pieces.append(seg_equity)
        running = float(seg_equity.iloc[-1])
        last_index = seg_equity.index[-1]

    full = pd.concat(pieces).sort_index()
    return pd.DataFrame({"timestamp": full.index, "equity": full.values})


def main() -> None:
    data = load("etf_daily")
    fees = FeeModel()

    combos = [
        Combo(lb, tn, mf)
        for lb, tn, mf in itertools.product(LOOKBACKS, TOP_NS, MOM_FILTERS)
    ]
    print(f"Pre-computing equity curves for {len(combos)} combos...")
    equity_by_label = precompute_equity(data, combos, fees)
    print()

    first_date = min(eq.index.min() for eq in equity_by_label.values())
    last_date = max(eq.index.max() for eq in equity_by_label.values())
    print(f"Available data: {first_date.date()} -> {last_date.date()}")

    # Define test windows: years from (first_date + train_years) to last_date.
    test_year_starts = pd.date_range(
        start=pd.Timestamp(first_date.year + TRAIN_YEARS, 1, 1),
        end=last_date,
        freq="YS",
    )
    test_year_starts = [t for t in test_year_starts if t + pd.DateOffset(years=TEST_YEARS) <= last_date + pd.Timedelta(days=1)]

    print(f"Test windows ({TEST_YEARS}y each, preceded by {TRAIN_YEARS}y train): {len(test_year_starts)}")
    print()

    selections: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    selection_log: list[dict] = []

    for test_start in test_year_starts:
        test_end = test_start + pd.DateOffset(years=TEST_YEARS)
        train_start = test_start - pd.DateOffset(years=TRAIN_YEARS)
        train_end = test_start

        scored = [
            (label, sharpe_in_window(eq, train_start, train_end))
            for label, eq in equity_by_label.items()
        ]
        scored = [(l, s) for l, s in scored if not np.isnan(s)]
        scored.sort(key=lambda x: x[1], reverse=True)
        if not scored:
            continue
        best_label, best_train_sharpe = scored[0]
        oos_sharpe = sharpe_in_window(equity_by_label[best_label], test_start, test_end)

        selections.append((test_start, test_end, best_label))
        selection_log.append({
            "test_year": test_start.year,
            "selected": best_label,
            "train_sharpe": round(best_train_sharpe, 3),
            "oos_sharpe": round(oos_sharpe, 3),
        })

    print("=== Selection log ===")
    print(pd.DataFrame(selection_log).to_string(index=False))
    print()

    oos_eq = stitch_oos(selections, equity_by_label, INITIAL_CAPITAL_INR)
    oos_metrics = metrics.compute(oos_eq, pd.DataFrame(columns=["timestamp"]))

    # Buy-and-hold over the same OOS span.
    bh_full = engine.run(data, BuyAndHold("NIFTYBEES.NS"), INITIAL_CAPITAL_INR, fees)
    bh_eq_full = bh_full.equity.set_index("timestamp")["equity"].astype(float)
    oos_start = oos_eq["timestamp"].min()
    oos_end = oos_eq["timestamp"].max()
    bh_seg = bh_eq_full.loc[(bh_eq_full.index >= oos_start) & (bh_eq_full.index <= oos_end)]
    bh_oos_eq = pd.DataFrame({
        "timestamp": bh_seg.index,
        "equity": INITIAL_CAPITAL_INR * (1 + bh_seg.pct_change().fillna(0)).cumprod().values,
    })
    bh_oos_metrics = metrics.compute(bh_oos_eq, pd.DataFrame(columns=["timestamp"]))

    print("=== OOS comparison ===")
    rows = [
        ("Walk-forward ETF rotation (OOS)", oos_metrics),
        ("Buy & hold NIFTYBEES (same span)", bh_oos_metrics),
    ]
    print(metrics.format_table(rows))
    print()
    print(f"OOS span: {oos_start.date()} -> {oos_end.date()}")
    print()

    # === Plot OOS equity curves ===
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(oos_eq["timestamp"], oos_eq["equity"], label="Walk-forward ETF rotation (OOS)", linewidth=1.5)
    ax.plot(bh_oos_eq["timestamp"], bh_oos_eq["equity"], label="Buy & hold NIFTYBEES", linewidth=1.5)
    # Shade test-window boundaries
    for ts, _, _ in selections:
        ax.axvline(ts, color="gray", linestyle=":", alpha=0.3)
    ax.set_title("Walk-forward OOS equity vs buy-and-hold (₹10,000 starting)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity (₹)")
    ax.set_yscale("log")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    out_dir = PROJECT_ROOT / "data" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "walk_forward_oos.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"Saved plot: {out_path}")


if __name__ == "__main__":
    main()
