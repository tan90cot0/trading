"""Message templates for paper-trading Telegram notifications.

HTML format. Telegram's HTML parser supports: <b>, <i>, <code>, <pre>, <a>, <s>, <u>.
"""
from __future__ import annotations

from html import escape

from live.runner import RunReport
from live.state import PaperState


def _fmt_rupees(x: float) -> str:
    return f"₹{x:,.0f}"


def _fmt_pct(x: float, sign: bool = True) -> str:
    if sign:
        return f"{x*100:+.2f}%"
    return f"{x*100:.2f}%"


def daily_summary(report: RunReport, state: PaperState) -> str:
    """Short message for routine daily runs (no rebalance)."""
    total_ret = report.equity_after / state.initial_capital - 1.0
    daily_chg = (report.equity_after / report.equity_before - 1.0) if report.equity_before > 0 else 0.0

    lines = [
        f"📊 <b>Paper Trade — {escape(report.today)}</b>",
        "",
        f"Equity:    <b>{_fmt_rupees(report.equity_after)}</b>  ({_fmt_pct(total_ret)} since start)",
        f"Today:     {_fmt_pct(daily_chg)}",
        f"Positions: {len(state.positions)}",
    ]
    return "\n".join(lines)


def rebalance_alert(report: RunReport, state: PaperState, prev_positions: dict[str, float]) -> str:
    """Detailed alert for rebalance days."""
    new_set = set(state.positions.keys())
    old_set = set(prev_positions.keys())
    sold = sorted(old_set - new_set)
    bought = sorted(new_set - old_set)
    kept = sorted(new_set & old_set)

    total_ret = report.equity_after / state.initial_capital - 1.0

    lines = [
        f"🔁 <b>Rebalance — {escape(report.today)}</b>",
        "",
        f"Equity: <b>{_fmt_rupees(report.equity_after)}</b>  ({_fmt_pct(total_ret)})",
        f"Trades made: {report.trades_made}",
        "",
    ]
    if sold:
        lines.append("<b>Sold:</b>")
        for s in sold:
            lines.append(f"  • <code>{escape(s)}</code>")
        lines.append("")
    if bought:
        lines.append("<b>Bought:</b>")
        for s in bought:
            w = report.target_weights.get(s, 0.0) if report.target_weights else 0.0
            lines.append(f"  • <code>{escape(s)}</code>  ({w*100:.0f}%)")
        lines.append("")
    if kept:
        lines.append("<b>Kept:</b>")
        for s in kept:
            w = report.target_weights.get(s, 0.0) if report.target_weights else 0.0
            lines.append(f"  • <code>{escape(s)}</code>  ({w*100:.0f}%)")
        lines.append("")

    cum_fees = sum(t.fee for t in state.trades)
    lines.append(f"<i>Cumulative fees: {_fmt_rupees(cum_fees)}</i>")
    return "\n".join(lines)


def error_alert(message: str, today: str | None = None) -> str:
    """Send when something goes wrong (no data, exception, etc.)."""
    header = f"⚠️ <b>Paper Trade error</b>"
    if today:
        header += f" — {escape(today)}"
    return f"{header}\n\n<code>{escape(message)}</code>"


def startup_test() -> str:
    return (
        "✅ <b>Paper trading bot connected</b>\n\n"
        "You'll get daily summaries after each run and detailed alerts on "
        "rebalance days. If the bot stops messaging you for &gt;2 days during "
        "the work week, something is broken — check the cron logs."
    )
