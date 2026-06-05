"""Telegram notifier for paper-trading events.

Configuration lives in data/paper/telegram_config.json:
  {"bot_token": "...", "chat_id": "..."}

If the config is missing, the notifier silently degrades to a no-op — paper
trading still runs, you just don't get pinged. This means losing your phone
or bot token doesn't break the daily cycle.

Long messages auto-chunk to Telegram's 4096-char limit.
"""
from __future__ import annotations

import json
from pathlib import Path

import requests

from config import PROJECT_ROOT

CONFIG_PATH = PROJECT_ROOT / "data" / "paper" / "telegram_config.json"
TELEGRAM_API = "https://api.telegram.org/bot{token}/sendMessage"
MAX_MSG_LEN = 4000  # leave headroom under the 4096 hard limit


class TelegramNotifier:
    def __init__(self, bot_token: str, chat_id: str):
        self.bot_token = bot_token
        self.chat_id = str(chat_id)

    def send(self, text: str, parse_mode: str = "HTML") -> bool:
        """Send a message. Returns True on success. Never raises."""
        url = TELEGRAM_API.format(token=self.bot_token)
        for chunk in self._split(text):
            try:
                r = requests.post(
                    url,
                    json={
                        "chat_id": self.chat_id,
                        "text": chunk,
                        "parse_mode": parse_mode,
                        "disable_web_page_preview": True,
                    },
                    timeout=15,
                )
                if not r.ok:
                    print(f"  WARN: Telegram send failed: {r.status_code} {r.text}")
                    return False
            except Exception as e:
                print(f"  WARN: Telegram send exception: {type(e).__name__}: {e}")
                return False
        return True

    @staticmethod
    def _split(text: str) -> list[str]:
        if len(text) <= MAX_MSG_LEN:
            return [text]
        # Split on newlines to avoid breaking HTML tags mid-line.
        lines = text.split("\n")
        chunks: list[str] = []
        buf = ""
        for line in lines:
            if len(buf) + len(line) + 1 > MAX_MSG_LEN and buf:
                chunks.append(buf)
                buf = line
            else:
                buf = f"{buf}\n{line}" if buf else line
        if buf:
            chunks.append(buf)
        return chunks


def load() -> TelegramNotifier | None:
    """Return a notifier if config is present and valid, else None."""
    if not CONFIG_PATH.exists():
        return None
    try:
        cfg = json.loads(CONFIG_PATH.read_text())
        token = cfg.get("bot_token", "").strip()
        chat_id = str(cfg.get("chat_id", "")).strip()
        if not token or not chat_id:
            return None
        return TelegramNotifier(token, chat_id)
    except Exception as e:
        print(f"  WARN: failed to load telegram config: {e}")
        return None


def save_config(bot_token: str, chat_id: str) -> Path:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps({
        "bot_token": bot_token,
        "chat_id": str(chat_id),
    }, indent=2))
    return CONFIG_PATH
