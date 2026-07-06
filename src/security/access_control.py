"""Owner-only allowlist for the Telegram bot.

The bot handles personal financial (cashback) and interest data, so it must
never act on behalf of anyone but the owner, even if someone else discovers
the bot's username and messages it.
"""

from __future__ import annotations

import os


def owner_chat_id() -> str:
    value = os.environ.get("OWNER_CHAT_ID", "").strip()
    if not value:
        raise RuntimeError("OWNER_CHAT_ID is not set in the environment")
    return value


def is_authorized(chat_id: int | str) -> bool:
    return str(chat_id) == owner_chat_id()
