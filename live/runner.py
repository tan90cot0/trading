"""Paper-trading runner: the daily cycle.

Idempotent — running multiple times in one day does no harm:
  1. Mark-to-market is recorded per unique calendar date (overwrites same-day).
  2. Rebalance happens at most once per calendar month (gated by last_rebalance).
  3. New trades append to the trade log.

Typical schedule: run once daily after Indian market close (~16:00 IST), via
cron or launchd. On the first trading day of each month, it rebalances; on
all other days it just marks-to-market and logs.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from backtest.costs import FeeModel
from live import paper_broker, state
from live.feed import assemble_history, fetch_latest_bars
from strategies.base import Strategy


@dataclass
class RunReport:
    run_at: str
    today: str
    rebalance_attempted: bool
    rebalance_executed: bool
    target_weights: dict[str, float] | None
    trades_made: int
    equity_before: float
    equity_after: float
    notes: list[str]


def run_cycle(
    strategy: Strategy,
    universe: list[str],
    cached_history: pd.DataFrame,
    paper_state: state.PaperState,
    fees: FeeModel,
    force_rebalance: bool = False,
) -> RunReport:
    """Execute one daily cycle. Mutates `paper_state` in place."""
    notes: list[str] = []
    run_at = datetime.utcnow().isoformat()

    # 1. Fetch the latest bars and assemble full history.
    latest = fetch_latest_bars(universe, lookback_days=5)
    if latest.empty:
        notes.append("WARN: no fresh data from yfinance; using cached history only")
        history = cached_history
    else:
        history = assemble_history(cached_history, latest)

    today_ts = history["timestamp"].max()
    today_data = history[history["timestamp"] == today_ts]

    if today_data.empty:
        notes.append("WARN: no bars for the latest timestamp; aborting cycle")
        return RunReport(
            run_at=run_at, today=str(today_ts), rebalance_attempted=False,
            rebalance_executed=False, target_weights=None, trades_made=0,
            equity_before=0.0, equity_after=0.0, notes=notes,
        )

    close_prices = {row["symbol"]: float(row["close"])
                    for _, row in today_data.iterrows()
                    if pd.notna(row["close"]) and row["close"] > 0}
    open_prices = {row["symbol"]: float(row["open"])
                   for _, row in today_data.iterrows()
                   if pd.notna(row["open"]) and row["open"] > 0}

    equity_before = paper_broker.value_portfolio(paper_state, close_prices)

    # 2. Always evaluate the strategy. The strategy itself decides whether to
    #    rebalance (monthly cadence, or signal-event threshold check). On
    #    re-runs within the same day the strategy compares today's picks
    #    against yesterday's persisted picks and returns None — naturally idempotent.
    rebalance_due = True
    target = None
    rebalance_executed = False
    trades_made = 0

    if rebalance_due:
        # Strategy decides target weights based on history through CLOSE-OF-YESTERDAY.
        # Hydrate strategy's internal state from PaperState so signal-event mode can
        # compare new picks to yesterday's persisted picks.
        strategy.reset()
        if hasattr(strategy, "_last_picks"):
            strategy._last_picks = set(paper_state.strategy_last_picks)
        if hasattr(strategy, "_last_rebalance_ts") and paper_state.strategy_last_pick_date:
            try:
                strategy._last_rebalance_ts = pd.Timestamp(paper_state.strategy_last_pick_date)
            except (ValueError, TypeError):
                strategy._last_rebalance_ts = None

        prior = history[history["timestamp"] < today_ts]
        if prior.empty:
            notes.append("WARN: no prior bars for strategy decision; skipping rebalance")
        else:
            last_prior_ts = prior["timestamp"].max()
            target = strategy.on_bar(last_prior_ts, prior)
            if target is None:
                notes.append("Signal unchanged — no rebalance this run")
            else:
                trades = paper_broker.rebalance(
                    paper_state, target, open_prices, today_ts, fees,
                )
                trades_made = len(trades)
                rebalance_executed = trades_made > 0
                if rebalance_executed:
                    paper_state.last_rebalance = today_ts.isoformat()
                    notes.append(f"Rebalanced: {trades_made} fills")
                else:
                    notes.append("Rebalance attempted, but no trades filled (cash/price issues)")

            # Persist updated strategy state back to PaperState, even if no trades fired,
            # so the strategy's "last picks" memory survives until tomorrow.
            if hasattr(strategy, "_last_picks") and strategy._last_picks:
                paper_state.strategy_last_picks = sorted(strategy._last_picks)
            if hasattr(strategy, "_last_rebalance_ts") and strategy._last_rebalance_ts is not None:
                paper_state.strategy_last_pick_date = strategy._last_rebalance_ts.isoformat()

    # 3. Mark-to-market at today's close.
    equity_after = paper_broker.mark_to_market(paper_state, close_prices, today_ts)

    return RunReport(
        run_at=run_at,
        today=today_ts.date().isoformat(),
        rebalance_attempted=rebalance_due,
        rebalance_executed=rebalance_executed,
        target_weights=target,
        trades_made=trades_made,
        equity_before=equity_before,
        equity_after=equity_after,
        notes=notes,
    )
