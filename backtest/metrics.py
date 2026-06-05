"""Performance metrics from an equity curve.

Conventions:
  - Daily bars assumed (252 trading days/year).
  - Returns computed simple, not log.
  - Risk-free rate assumed 0 (we'll revisit if it matters for Indian context).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class Metrics:
    total_return: float
    cagr: float
    sharpe: float
    volatility: float
    max_drawdown: float
    max_drawdown_days: int
    win_rate: float
    n_trades: int
    n_days: int

    def as_row(self) -> dict[str, float]:
        return {
            "total_return": self.total_return,
            "cagr": self.cagr,
            "sharpe": self.sharpe,
            "volatility": self.volatility,
            "max_drawdown": self.max_drawdown,
            "max_dd_days": self.max_drawdown_days,
            "win_rate": self.win_rate,
            "n_trades": self.n_trades,
            "n_days": self.n_days,
        }


def _drawdown(equity: pd.Series) -> tuple[float, int]:
    """Return (max drawdown as negative fraction, longest underwater run in days)."""
    peak = equity.cummax()
    dd = equity / peak - 1.0
    max_dd = float(dd.min()) if len(dd) else 0.0

    underwater = (equity < peak).astype(int)
    longest = 0
    current = 0
    for u in underwater.to_numpy():
        if u:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return max_dd, longest


def compute(equity: pd.DataFrame, trades: pd.DataFrame) -> Metrics:
    """Compute summary metrics from an equity curve and trade log."""
    if equity.empty:
        raise ValueError("empty equity curve")

    eq = equity.set_index("timestamp")["equity"].astype(float)
    n_days = len(eq)
    rets = eq.pct_change().dropna()

    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0)

    span_years = (eq.index[-1] - eq.index[0]).days / 365.25
    if eq.iloc[-1] <= 0 or eq.iloc[0] <= 0 or span_years <= 0:
        cagr = -1.0   # bankrupt: total wipeout
    else:
        cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1.0 / span_years) - 1.0

    if len(rets) > 1 and rets.std(ddof=1) > 0:
        sharpe = (rets.mean() / rets.std(ddof=1)) * np.sqrt(TRADING_DAYS)
        vol = rets.std(ddof=1) * np.sqrt(TRADING_DAYS)
    else:
        sharpe = 0.0
        vol = 0.0

    max_dd, max_dd_days = _drawdown(eq)
    win_rate = float((rets > 0).mean()) if len(rets) else 0.0

    return Metrics(
        total_return=total_return,
        cagr=float(cagr),
        sharpe=float(sharpe),
        volatility=float(vol),
        max_drawdown=max_dd,
        max_drawdown_days=int(max_dd_days),
        win_rate=win_rate,
        n_trades=int(len(trades)),
        n_days=int(n_days),
    )


def format_table(rows: list[tuple[str, Metrics]]) -> str:
    """Pretty-print metrics across multiple strategies."""
    header = f"{'strategy':<32} {'total':>9} {'cagr':>8} {'sharpe':>7} {'vol':>7} {'maxdd':>8} {'dd_days':>8} {'win%':>6} {'trades':>7}"
    lines = [header, "-" * len(header)]
    for name, m in rows:
        lines.append(
            f"{name[:32]:<32} "
            f"{m.total_return*100:>+8.1f}% "
            f"{m.cagr*100:>+7.1f}% "
            f"{m.sharpe:>7.2f} "
            f"{m.volatility*100:>6.1f}% "
            f"{m.max_drawdown*100:>+7.1f}% "
            f"{m.max_drawdown_days:>8d} "
            f"{m.win_rate*100:>5.1f}% "
            f"{m.n_trades:>7d}"
        )
    return "\n".join(lines)
