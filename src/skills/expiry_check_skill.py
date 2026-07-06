"""Agent skill: deterministic core of the cashback-expiry check.

reminder_agent (an LlmAgent) calls this as a tool to get the *facts*
(which banks are missing this month), then only has to phrase the Telegram
message - keeping the actually-important comparison logic outside the LLM's
hands, per SCHEMA.md's expiry rule for cashback/<YYYY-MM>.md pages.
"""

from __future__ import annotations

import datetime
import re

from src.mcp_servers.wiki_server import read_page

_BULLET_RE = re.compile(r"^\s*-\s*(.+?)\s*$")
_BOLD_NAME_RE = re.compile(r"\*\*(.+?)\*\*")


def _normalize(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip().casefold()


def _registered_banks() -> list[str]:
    text = read_page("cashback/_banks_registry.md")
    names = []
    for line in text.splitlines():
        m = _BULLET_RE.match(line)
        if not m:
            continue
        raw = m.group(1)
        bold = _BOLD_NAME_RE.search(raw)
        names.append(bold.group(1) if bold else raw)
    return names


def _banks_in_month_page(month: str) -> set[str]:
    text = read_page(f"cashback/{month}.md")
    found = set()
    for line in text.splitlines():
        m = _BULLET_RE.match(line)
        if not m:
            continue
        bold = _BOLD_NAME_RE.search(m.group(1))
        if bold:
            found.add(_normalize(bold.group(1)))
    return found


def expiry_check(month: str = "") -> dict:
    """Returns which registered banks have no cashback entry for a month.

    Args:
      month: "YYYY-MM". Empty means the current month.

    Returns a dict: {"month": str, "missing_banks": list[str]}.
    """
    month = month.strip() or datetime.date.today().strftime("%Y-%m")
    registered = _registered_banks()
    present = _banks_in_month_page(month)
    missing = [b for b in registered if _normalize(b) not in present]
    return {"month": month, "missing_banks": missing}
