"""Find saved wiki movies whose cast includes a given actor (via web search).

Wiki entries often omit cast credits (Kinopoisk screenshots name the lead only),
so keyword search in the wiki cannot match actor names. This skill lists every
saved movie and asks the web_search backend whether the actor appears in each.
"""

from __future__ import annotations

import re

from src.mcp_servers.web_search_server import web_search
from src.mcp_servers.wiki_server import read_page

_ENTRY_START = re.compile(r"^- \*\*(.+?)\*\*(?:\s*\((.+?)\))?", re.MULTILINE)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_ADDED_ON = re.compile(r"(?:добавлено|просмотрено)\s+((?:19|20)\d{2})")


def _film_year(block: str) -> str:
    added = _ADDED_ON.search(block)
    skip = {added.group(1)} if added else set()
    # Prefer explicit release-year patterns in enrichment / metadata.
    for pattern in (
        r"(?:19|20)\d{2}\s*г\.",
        r"Enrichment:.*?(?:19|20)\d{2}",
        r"(?:USA|США|France|Francia|Canada|UK)[,\s]+(?:19|20)\d{2}",
        r",\s*(?:19|20)\d{2},",
    ):
        match = re.search(pattern, block, re.IGNORECASE)
        if match:
            year_match = _YEAR.search(match.group(0))
            if year_match and year_match.group(0) not in skip:
                return year_match.group(0)
    for year_match in _YEAR.finditer(block):
        year = year_match.group(0)
        if year not in skip:
            return year
    return ""


def _movies_from_page(page: str, label: str) -> list[dict[str, str]]:
    text = read_page(page)
    if not text:
        return []

    starts = list(_ENTRY_START.finditer(text))
    entries: list[dict[str, str]] = []
    for index, match in enumerate(starts):
        block_end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        block = text[match.start() : block_end]
        primary = match.group(1).strip()
        alias = (match.group(2) or "").strip()
        year = _film_year(block)
        labels = [primary]
        if alias:
            labels.append(alias)
        entries.append(
            {
                "page": label,
                "primary": primary,
                "alias": alias,
                "year": year,
                "labels": " / ".join(labels),
            }
        )
    return entries


def movies_by_actor(actor: str) -> str:
    """Return which saved movies (want_to_watch + watched) feature `actor` in the cast.

    Uses web search because cast is usually missing from wiki page text.
    """
    actor = actor.strip()
    if not actor:
        return "Actor name is required."

    saved: list[dict[str, str]] = []
    saved.extend(_movies_from_page("movies/want_to_watch.md", "want_to_watch"))
    saved.extend(_movies_from_page("movies/watched.md", "watched"))
    if not saved:
        return "No movies saved in the wiki yet."

    lines = []
    for index, entry in enumerate(saved, start=1):
        year_bit = f", {entry['year']}" if entry["year"] else ""
        lines.append(f"{index}. {entry['labels']}{year_bit} [{entry['page']}]")

    movie_list = "\n".join(lines)
    return web_search(
        "For EACH numbered saved movie below, does "
        f"{actor} appear in the cast (any billed role counts, including supporting)? "
        "Answer one line per movie: '<number>. YES' or '<number>. NO'. "
        "If YES, add the canonical English film title and role if known. "
        "Movies may be listed under localized titles — use web facts, not just "
        "the literal wiki spelling (e.g. 'Дар / Gift' is the 2000 film 'The Gift').\n\n"
        f"Saved movies:\n{movie_list}"
    )
