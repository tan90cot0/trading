# Paper Trading

A live-data, simulated-fill harness for the multi-factor PIT strategy. Real
prices, fake money. Same fee/slippage model as the backtest.

## What it does

Each daily run:
1. Loads cached state (cash, positions, trade log).
2. Fetches the most recent ~5 days of bars from yfinance for our universe.
3. Appends them to the cached historical parquet.
4. On the first run-day of a new calendar month: runs `MultiFactorPIT`,
   gets target weights, simulates rebalance at today's open.
5. Marks portfolio to today's close.
6. Saves state + writes per-run log to `data/paper/logs/`.

Idempotent: running multiple times in the same day will not double-trade.
Rebalance is gated by `last_rebalance` month.

## Telegram notifications

The bot will message you after every daily run: a quick summary on mark-to-market
days, a detailed rebalance alert on the first trading day of each month, and
an error alert if anything blows up.

### One-time setup (5 minutes)

1. Open Telegram on your phone. Search for **@BotFather**.
2. Send `/newbot`. Pick a name (any). Pick a username (must end in `bot`).
3. BotFather sends you a token. Copy it — looks like `1234567890:AAEh-abc...`
4. **Search for your new bot's username and send it any message** (e.g. "hi").
   This step is required — Telegram won't tell us your chat_id until you
   message the bot first.
5. Run the setup helper:
   ```
   .venv/bin/python scripts/setup_telegram.py
   ```
   Paste the token when prompted. It auto-finds your chat_id from the
   message you sent, saves the config, and sends a test "connected" message.

Config is saved at `data/paper/telegram_config.json` — **don't commit this
file**, it contains the bot token.

### Behavior

- **No Telegram config?** Paper trading runs silently. Notifications are
  off, no errors. Safe default.
- **Config present?** Every run sends one message. Daily summary on routine
  days; rebalance alert on month-start.
- **Run fails?** Bot sends an error message before re-raising the exception.

## Files

```
live/
  state.py            — JSON state model (cash, positions, trades, equity)
  feed.py             — yfinance live-data fetcher + history assembler
  paper_broker.py     — simulated fills using backtest cost model
  runner.py           — daily cycle orchestrator

scripts/
  paper_trade.py      — daily entry point (run this)
  paper_status.py     — read-only status report
  run_paper_daily.sh  — cron-friendly wrapper

data/paper/
  state.json          — persistent state
  logs/run_*.json     — per-run audit log
  logs/cron_*.log     — cron stdout/stderr
```

## Operating procedure

### First run
```
.venv/bin/python scripts/paper_trade.py
```
Initializes state at `INITIAL_CAPITAL` (default ₹1,00,000), runs the
strategy, simulates the first rebalance.

### Check status (read-only)
```
.venv/bin/python scripts/paper_status.py
```

### Force a rebalance (testing only)
```
.venv/bin/python scripts/paper_trade.py --force-rebalance
```

### Reset everything (DESTRUCTIVE)
```
.venv/bin/python scripts/paper_trade.py --reset
```

## Scheduling — daily run

### Option A: cron (simplest)

Run `crontab -e` and add this line. It runs at 16:30 IST = 11:00 UTC every day
(Indian market closes 15:30 IST; yfinance reflects close prints within ~30 min):

```
0 11 * * * /Users/aryan/Desktop/personal/trading/scripts/run_paper_daily.sh
```

The wrapper writes to `data/paper/logs/cron_YYYYMMDD.log`. To check what
happened recently:
```
tail -50 data/paper/logs/cron_$(date -u +%Y%m%d).log
```

Cron runs on weekends and holidays too; the script handles "no new bar today"
gracefully (logs and exits).

### Option B: launchd (macOS native)

Create `~/Library/LaunchAgents/com.aryan.papertrading.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.aryan.papertrading</string>
    <key>ProgramArguments</key>
    <array>
        <string>/Users/aryan/Desktop/personal/trading/scripts/run_paper_daily.sh</string>
    </array>
    <key>StartCalendarInterval</key>
    <dict>
        <key>Hour</key><integer>16</integer>
        <key>Minute</key><integer>30</integer>
    </dict>
    <key>StandardOutPath</key>
    <string>/Users/aryan/Desktop/personal/trading/data/paper/logs/launchd.out.log</string>
    <key>StandardErrorPath</key>
    <string>/Users/aryan/Desktop/personal/trading/data/paper/logs/launchd.err.log</string>
</dict>
</plist>
```

Then:
```
launchctl load ~/Library/LaunchAgents/com.aryan.papertrading.plist
```

Note: `StartCalendarInterval` uses LOCAL time. 16:30 above = 4:30 PM local
time. If you're in IST, that's after market close. If you're not in IST,
adjust accordingly.

To disable: `launchctl unload ~/Library/LaunchAgents/com.aryan.papertrading.plist`

## What to watch

- **First few days**: Verify trades fired and equity is being tracked. Check
  `data/paper/state.json` for positions.
- **Around month-end**: After the first trading day of the new month, expect
  a rebalance. The trade log should show 2-10 fills (sells of old positions,
  buys of new picks).
- **Drift vs backtest**: After 3 months, compare paper-trade Sharpe to the
  walk-forward OOS Sharpe of 0.96. They should be in the same ballpark; large
  divergences point to integration bugs or data-quality issues.
- **Fee drag**: Each rebalance costs ~₹200-400 (5 sells + 5 buys × ₹20 min).
  Cumulative fees showing up in `paper_status.py`.

## Caveats

1. **Fundamentals data is stale.** PIT fundamentals end at Dec-2024 quarter
   (NSE API stopped updating). The strategy uses the latest available
   filing as-of each rebalance date; for live use, this gets progressively
   more stale until we plug in a fresh source.
2. **Universe is fixed.** Same 114 stocks as backtest. Doesn't track index
   changes.
3. **End-of-day only.** yfinance has ~30 min delay after market close.
   Intraday strategies wouldn't work with this feed.
4. **No corporate actions handling.** Splits/bonuses during the paper period
   would mis-adjust positions. Re-fetching the cached history weekly via
   `scripts/fetch_stocks_extended.py` will keep this in sync.

## Going live (later)

When you're ready to switch from paper to real orders:
1. Open Dhan account, generate API access token.
2. Add `live/brokers/dhan.py` with the same interface as `paper_broker.py`.
3. Swap the import in `scripts/paper_trade.py` from paper_broker → dhan.
4. Start with very small capital (₹5-10k) and verify orders are placing.

The strategy code does not change between paper and live.
