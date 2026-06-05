#!/bin/bash
# Wrapper to run paper_trade.py from cron/launchd.
# Activates the project venv, runs the script, appends to a daily log.

set -euo pipefail

PROJECT_DIR="/Users/aryan/trading"
LOG_DIR="$PROJECT_DIR/data/paper/logs"
mkdir -p "$LOG_DIR"

LOG_FILE="$LOG_DIR/cron_$(date -u +%Y%m%d).log"

cd "$PROJECT_DIR"
{
    echo "===== Run at $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
    "$PROJECT_DIR/.venv/bin/python" "$PROJECT_DIR/scripts/paper_trade.py"
    echo
} >> "$LOG_FILE" 2>&1
