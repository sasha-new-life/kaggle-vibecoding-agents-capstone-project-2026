"""Agent skill: deterministic progress count for the closed games/huzzle.md catalog.

wiki_writer_agent uses this to write an accurate index.md summary (LLMs are
unreliable at counting checkboxes by eye); query_agent uses it to answer
"как продвигается Huzzle" style questions without re-reading/recounting itself.
"""

from __future__ import annotations

import re

from src.mcp_servers.wiki_server import read_page
from src.response_language import bot_strings

_SECTION_RE = re.compile(r"^## (.+)$", re.MULTILINE)
_ITEM_RE = re.compile(r"^- \[( |x)\] (.+)$", re.MULTILINE)


def games_progress_summary() -> str:
    """Returns solved/total counts for games/huzzle.md, overall and per section."""
    text = read_page("games/huzzle.md")
    if not text:
        return "games/huzzle.md пуст."

    sections = list(_SECTION_RE.finditer(text))
    lines = []
    total_solved = total_count = 0
    for i, sec in enumerate(sections):
        start = sec.end()
        end = sections[i + 1].start() if i + 1 < len(sections) else len(text)
        chunk = text[start:end]
        items = _ITEM_RE.findall(chunk)
        solved = sum(1 for checked, _ in items if checked == "x")
        total_solved += solved
        total_count += len(items)
        lines.append(f"{sec.group(1)}: {solved}/{len(items)}")

    header = f"Всего: {total_solved}/{total_count} решено"
    return header + "\n" + "\n".join(lines)


def games_check(title: str) -> str:
    """Read-only lookup: is `title` in the games/huzzle.md catalog, and if so,
    is it already solved? Never modifies the wiki - used for "do I already
    own/solve this puzzle" questions (e.g. while shopping), as opposed to the
    ingest flow which actually checks the box."""
    ui = bot_strings()
    needle = title.strip().lower()
    if not needle:
        return ui.game_no_title
    text = read_page("games/huzzle.md")
    for line in text.splitlines():
        m = re.match(r"^- \[( |x)\] (.+)$", line.strip())
        if m and needle in m.group(2).lower():
            checked, name = m.groups()
            status = ui.game_solved if checked == "x" else ui.game_unsolved
            return f'"{name}" — {status}.'
    return ui.game_not_found.format(title=title)
