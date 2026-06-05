"""Parameter sweep for ETF rotation. Tests robustness of the edge.

A real edge has a smooth parameter surface — small parameter changes shouldn't
dramatically change results. A spiky surface where only one config works is the
signature of overfitting.

We sweep:
    lookback_days  in {21, 42, 63, 84, 126, 189, 252}    (1m to 1y)
    top_n          in {1, 2, 3}
    momentum_filter in {True, False}                     (cash fallback or not)

Total: 7 * 3 * 2 = 42 configurations.
"""
from __future__ import annotations

import itertools
import sys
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


def main() -> None:
    data = load("etf_daily")
    fees = FeeModel()

    # Baseline: buy-and-hold the broad index for comparison.
    bh = engine.run(data, BuyAndHold("NIFTYBEES.NS"), INITIAL_CAPITAL_INR, fees)
    bh_m = metrics.compute(bh.equity, bh.trades)
    print(f"Baseline:  BH NIFTYBEES   "
          f"CAGR {bh_m.cagr*100:+.2f}%  Sharpe {bh_m.sharpe:.3f}  "
          f"MaxDD {bh_m.max_drawdown*100:+.1f}%\n")

    rows: list[dict] = []
    for lookback, top_n, mom in itertools.product(LOOKBACKS, TOP_NS, MOM_FILTERS):
        strat = ETFRotation(
            symbols=ETF_UNIVERSE,
            lookback_days=lookback,
            top_n=top_n,
            cash_symbol=CASH_SYMBOL if mom else None,
            require_positive_momentum=mom,
        )
        result = engine.run(data, strat, INITIAL_CAPITAL_INR, fees)
        m = metrics.compute(result.equity, result.trades)
        rows.append({
            "lookback": lookback,
            "top_n": top_n,
            "mom_filter": mom,
            **m.as_row(),
        })

    df = pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)

    out_dir = PROJECT_ROOT / "data" / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "etf_rotation_sweep.csv", index=False)

    # === Robustness analysis ===
    print("=== Robustness ===")
    print(f"Configurations tested: {len(df)}")
    print(f"Median Sharpe across configs:        {df['sharpe'].median():.3f}")
    print(f"Mean Sharpe across configs:          {df['sharpe'].mean():.3f}")
    print(f"% of configs with positive Sharpe:   {(df['sharpe'] > 0).mean()*100:.0f}%")
    print(f"% of configs beating BH NIFTYBEES:   {(df['sharpe'] > bh_m.sharpe).mean()*100:.0f}%")
    print(f"% of configs beating BH CAGR:        {(df['cagr'] > bh_m.cagr).mean()*100:.0f}%")
    print(f"Sharpe range: {df['sharpe'].min():.2f}  to  {df['sharpe'].max():.2f}")
    print()

    # === Top 10 ===
    print("=== Top 10 by Sharpe ===")
    top = df.head(10)[["lookback", "top_n", "mom_filter", "cagr", "sharpe", "max_drawdown", "n_trades"]].copy()
    top["cagr"] = (top["cagr"] * 100).round(2)
    top["sharpe"] = top["sharpe"].round(3)
    top["max_drawdown"] = (top["max_drawdown"] * 100).round(1)
    print(top.to_string(index=False))
    print()

    # === Bottom 5 ===
    print("=== Worst 5 by Sharpe ===")
    bot = df.tail(5)[["lookback", "top_n", "mom_filter", "cagr", "sharpe", "max_drawdown", "n_trades"]].copy()
    bot["cagr"] = (bot["cagr"] * 100).round(2)
    bot["sharpe"] = bot["sharpe"].round(3)
    bot["max_drawdown"] = (bot["max_drawdown"] * 100).round(1)
    print(bot.to_string(index=False))
    print()

    # === Heatmaps ===
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for col_i, mom in enumerate(MOM_FILTERS):
        sub = df[df["mom_filter"] == mom]
        for row_i, metric_name in enumerate(["sharpe", "cagr"]):
            ax = axes[row_i, col_i]
            pivot = sub.pivot(index="top_n", columns="lookback", values=metric_name)
            pivot = pivot.reindex(index=TOP_NS, columns=LOOKBACKS)
            display = pivot * (100 if metric_name == "cagr" else 1)
            im = ax.imshow(display.values, cmap="RdYlGn", aspect="auto",
                           vmin=display.values.min(), vmax=display.values.max())
            ax.set_xticks(range(len(LOOKBACKS)), LOOKBACKS)
            ax.set_yticks(range(len(TOP_NS)), TOP_NS)
            ax.set_xlabel("lookback (days)")
            ax.set_ylabel("top_n")
            ax.set_title(f"{metric_name.upper()}  |  mom_filter={mom}")
            for i in range(len(TOP_NS)):
                for j in range(len(LOOKBACKS)):
                    val = display.values[i, j]
                    label = f"{val:+.2f}" if metric_name == "sharpe" else f"{val:+.1f}%"
                    ax.text(j, i, label, ha="center", va="center", fontsize=9, color="black")
            fig.colorbar(im, ax=ax, fraction=0.04)

    fig.suptitle("ETF rotation: parameter sensitivity (real fees, full sample)", fontsize=13)
    fig.tight_layout()
    out_path = out_dir / "etf_rotation_heatmap.png"
    fig.savefig(out_path, dpi=120)
    print(f"Saved CSV:     {out_dir / 'etf_rotation_sweep.csv'}")
    print(f"Saved heatmap: {out_path}")


if __name__ == "__main__":
    main()
