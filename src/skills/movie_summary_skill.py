"""Agent skill: deterministic retrieval of the movie lists.

A "skill" here is a narrow, dependency-free Python function exposed as an
ADK tool (ADK wraps a bare callable into a FunctionTool automatically) - as
opposed to letting an LLM agent freely improvise file access. It reuses the
same sandboxed path resolution as the wiki MCP server, since this is trusted
in-process code, not an LLM-authored tool call.
"""

from __future__ import annotations

import re

from src.mcp_servers.wiki_server import read_page

_ENTRY_START = re.compile(r"^- \*\*(.+?)\*\*", re.MULTILINE)


def movie_summary(status: str = "want_to_watch") -> str:
    """Returns the raw contents of the movies list.

    Args:
      status: either "want_to_watch" or "watched".
    """
    if status not in ("want_to_watch", "watched"):
        return "status must be 'want_to_watch' or 'watched'"
    content = read_page(f"movies/{status}.md")
    return content or f"movies/{status}.md пуст."


def list_movie_entries(status: str = "want_to_watch") -> list[dict]:
    """Deterministically splits movies/<status>.md into one block per
    top-level "- **Title**" entry (regex-based, cannot skip/merge entries the
    way re-reading and manually re-transcribing the page by eye can).

    Use this INSTEAD of movie_summary whenever you're about to render a movie
    list: it guarantees you see every single saved entry exactly once, so you
    always know the true count up front before extracting fields / calling
    render_movie_list - no separate count check needed, and nothing can be
    silently dropped.

    Returns a list of {"title": <raw title as stored>, "text": <that entry's
    full raw block, including its own sub-bullets/enrichment line>} dicts, in
    file order. Titles here are exactly as stored in the wiki (may still be a
    localized/Russian title) - resolve the canonical release title yourself
    per query_agent rule 8 before rendering.
    """
    if status not in ("want_to_watch", "watched"):
        return [{"error": "status must be 'want_to_watch' or 'watched'"}]
    content = read_page(f"movies/{status}.md")
    if not content:
        return []
    starts = list(_ENTRY_START.finditer(content))
    entries = []
    for i, match in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(content)
        entries.append(
            {"title": match.group(1).strip(), "text": content[match.start() : end].strip()}
        )
    return entries
