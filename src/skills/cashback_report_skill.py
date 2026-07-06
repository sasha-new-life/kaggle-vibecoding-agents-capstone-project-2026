"""Agent skill: deterministic cashback report for a given month."""

from __future__ import annotations

import datetime

from src.mcp_servers.wiki_server import read_page


def cashback_report(month: str = "") -> str:
    """Returns the raw cashback entries for a month.

    Args:
      month: "YYYY-MM", e.g. "2026-07". Empty means the current month.
    """
    month = month.strip() or datetime.date.today().strftime("%Y-%m")
    content = read_page(f"cashback/{month}.md")
    if not content:
        return f"За {month} скринов кэшбека ещё нет."
    return content
