"""One-time setup for Telegram notifications.

Workflow:
  1. Create a bot via @BotFather (in Telegram):
       /newbot  →  pick a name  →  pick a username ending in 'bot'
     It will give you a token like  1234567890:AAEh-abcDEFghijklMNOpqr
  2. SEND ANY MESSAGE to your new bot from your Telegram app
     (e.g. just say "hi"). This is required — Telegram won't tell us your
     chat_id until the bot has received a message from you.
  3. Run this script:
       .venv/bin/python scripts/setup_telegram.py
     Paste the token when prompted. It will fetch your chat_id from the
     pending updates, save the config, and send a test message.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

from live import notifier
from live.messages import startup_test

GET_UPDATES = "https://api.telegram.org/bot{token}/getUpdates"


def find_chat_id(token: str) -> str | None:
    """Read recent updates from the bot and return the most recent chat_id."""
    r = requests.get(GET_UPDATES.format(token=token), timeout=15)
    if not r.ok:
        print(f"  Telegram getUpdates failed: {r.status_code} {r.text[:200]}")
        return None
    data = r.json()
    if not data.get("ok"):
        print(f"  Telegram returned error: {data}")
        return None
    updates = data.get("result", [])
    if not updates:
        return None
    # Most recent message
    for upd in reversed(updates):
        msg = upd.get("message") or upd.get("edited_message")
        if msg and msg.get("chat", {}).get("id"):
            return str(msg["chat"]["id"])
    return None


def main() -> None:
    print(__doc__)
    token = input("Paste your bot token: ").strip()
    if not token or ":" not in token:
        print("Invalid token; must look like 1234567890:AAEh-abc...")
        sys.exit(1)

    print("\nLooking for your most recent message to the bot...")
    chat_id = find_chat_id(token)
    if not chat_id:
        print()
        print("No messages found from you yet. Please:")
        print("  1. Open Telegram, find your bot.")
        print("  2. Tap Start (or send any message).")
        print("  3. Re-run this script.")
        sys.exit(1)

    print(f"Found chat_id: {chat_id}")
    path = notifier.save_config(token, chat_id)
    print(f"Saved config: {path}")

    bot = notifier.load()
    if bot is None:
        print("Config loaded back as None — something is off.")
        sys.exit(1)

    print("\nSending test message...")
    ok = bot.send(startup_test())
    if ok:
        print("✅  Sent. Check your Telegram.")
    else:
        print("❌  Send failed. Check the token and re-run.")
        sys.exit(1)


if __name__ == "__main__":
    main()
