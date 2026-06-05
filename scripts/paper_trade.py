"""Paper-trading entry point. Run this daily.

Default schedule:
  * Indian market closes 15:30 IST. yfinance reflects close prints within ~30 min.
  * Run this script daily at ~16:30 IST (11:00 UTC) via cron or launchd.
  * On the first trading day of each month, it rebalances.
  * On all other days, it just marks-to-market.

Initial run sets up state at the configured capital. Subsequent runs resume
from saved state.

Configuration is at the top of this file — edit and re-run.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from backtest.costs import FeeModel
from config import DATA_PROCESSED, PROJECT_ROOT
from live import messages, notifier, state
from live.runner import run_cycle
from market_data.fetch import load as load_history
from strategies.multi_factor_pit import MultiFactorPIT

# ----- Configuration -----
INITIAL_CAPITAL = 100_000.0   # ₹1L — below this, fees swamp the strategy
STRATEGY_PARAMS = dict(
    lookback_days=189,
    skip_days=0,
    top_n=5,
    weight_momentum=1.0,
    weight_value=1.0,
    weight_quality=1.0,
    # Signal-event rebalancing: trade when picks change meaningfully, not just
    # by the calendar. In-sample Sharpe 1.07 (vs 0.98 for monthly).
    rebalance_mode="signal_event",
    signal_change_threshold=2,        # rebalance when 2+ of top-5 change
    max_days_between_rebalances=35,   # safety net: at least one rebal per ~month
)
STRATEGY_NAME = "mfpit_top5_lb189_sk0_val_qual_evt2"


def build_strategy(universe: list[str], parsed_fundamentals: pd.DataFrame) -> MultiFactorPIT:
    return MultiFactorPIT(
        universe=universe,
        parsed_fundamentals=parsed_fundamentals,
        **STRATEGY_PARAMS,
    )


def write_run_log(report, paper_state: state.PaperState) -> None:
    log_dir = state.STATE_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"run_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.json"
    payload = {
        "report": {
            "run_at": report.run_at,
            "today": report.today,
            "rebalance_attempted": report.rebalance_attempted,
            "rebalance_executed": report.rebalance_executed,
            "target_weights": report.target_weights,
            "trades_made": report.trades_made,
            "equity_before": report.equity_before,
            "equity_after": report.equity_after,
            "notes": report.notes,
        },
        "positions_after_run": paper_state.positions,
        "cash_after_run": paper_state.cash,
        "total_trades_to_date": len(paper_state.trades),
    }
    log_path.write_text(json.dumps(payload, indent=2, default=str))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-rebalance", action="store_true",
                        help="Force a rebalance regardless of last-rebalance date")
    parser.add_argument("--reset", action="store_true",
                        help="Wipe state and start fresh (DANGEROUS)")
    args = parser.parse_args()

    if args.reset and state.STATE_FILE.exists():
        print(f"Wiping {state.STATE_FILE}")
        state.STATE_FILE.unlink()

    stocks_history = load_history("stocks_extended_daily")
    universe = sorted(stocks_history["symbol"].unique().tolist())
    parsed_fundamentals = pd.read_parquet(DATA_PROCESSED / "parsed_fundamentals.parquet")

    print(f"Universe: {len(universe)} stocks")
    print(f"PIT fundamentals: {len(parsed_fundamentals):,} filings, "
          f"{parsed_fundamentals['symbol'].nunique()} symbols")
    print(f"Cached history range: {stocks_history['timestamp'].min().date()} "
          f"→ {stocks_history['timestamp'].max().date()}\n")

    paper_state = state.initialize_if_missing(INITIAL_CAPITAL, STRATEGY_NAME)
    prev_positions = dict(paper_state.positions)  # snapshot before run for diff
    print(f"State: cash=₹{paper_state.cash:,.0f}, "
          f"positions={len(paper_state.positions)}, "
          f"last_rebalance={paper_state.last_rebalance or 'never'}\n")

    strategy = build_strategy(universe, parsed_fundamentals)
    fees = FeeModel()

    bot = notifier.load()

    try:
        report = run_cycle(
            strategy=strategy,
            universe=universe,
            cached_history=stocks_history,
            paper_state=paper_state,
            fees=fees,
            force_rebalance=args.force_rebalance,
        )
    except Exception as e:
        if bot:
            bot.send(messages.error_alert(f"{type(e).__name__}: {e}"))
        raise

    state.save(paper_state)
    write_run_log(report, paper_state)

    if bot:
        if report.rebalance_executed:
            bot.send(messages.rebalance_alert(report, paper_state, prev_positions))
        else:
            bot.send(messages.daily_summary(report, paper_state))

    print("=" * 60)
    print(f"Run at:               {report.run_at}")
    print(f"Today's bar:          {report.today}")
    print(f"Equity before:        ₹{report.equity_before:,.2f}")
    print(f"Equity after MTM:     ₹{report.equity_after:,.2f}")
    print(f"Rebalance attempted:  {report.rebalance_attempted}")
    print(f"Rebalance executed:   {report.rebalance_executed}")
    print(f"Trades made:          {report.trades_made}")
    if report.target_weights:
        print(f"Target weights:")
        for sym, w in sorted(report.target_weights.items(), key=lambda x: -x[1]):
            print(f"  {sym:20} {w*100:5.1f}%")
    print(f"\nNotes:")
    for n in report.notes:
        print(f"  • {n}")
    print()
    total_ret = report.equity_after / paper_state.initial_capital - 1.0
    print(f"Total return since {paper_state.created_at[:10]}: {total_ret*100:+.2f}%")
    print(f"Current positions ({len(paper_state.positions)}):")
    for sym, shares in sorted(paper_state.positions.items()):
        print(f"  {sym:20} {shares:8.2f} shares")


if __name__ == "__main__":
    main()
