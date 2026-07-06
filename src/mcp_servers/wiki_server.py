"""MCP server exposing the wiki (wiki/) as a small set of sandboxed tools.

This is the only way any agent is allowed to touch the wiki directory — no
agent ever does raw filesystem I/O on wiki/. That gives us a single choke
point for the security guarantees described in wiki/SCHEMA.md: writes can
only land inside wiki/, path traversal is rejected, and every write is
force-paired with an index.md/log.md update by the caller's own discipline
(enforced by SCHEMA.md, not by this server).

Targeted editing tools (append_entry/update_entry/append_sub_line/move_entry/
delete_entry/check_game/upsert_index_line) exist because write_page() fully
overwrites a page, and used to be the ONLY way to edit anything - which means
every single edit required an LLM agent to retype the entire existing page
content from memory before writing it back. When it forgot or dropped part of
what it had read (which happened repeatedly - see wiki_history/ backups and
scripts/RECOVERY_TODO.md), the rest of the page was silently destroyed. These
tools instead parse out just the one entry/line being touched and leave every
byte of the rest of the file untouched, so a page can never be corrupted by an
agent simply forgetting to carry an unrelated entry forward. write_page still
exists for genuine full-page restructuring, but should be a last resort.
"""

from __future__ import annotations

import datetime
import re
from pathlib import Path

from mcp.server.fastmcp import FastMCP

WIKI_ROOT = (Path(__file__).resolve().parent.parent.parent / "wiki").resolve()

# Every mutating tool snapshots the page here (outside wiki/, so it's
# invisible to list_pages/search_index and can't be touched by the agent)
# right before changing it, so any mistake is always recoverable.
WIKI_HISTORY_ROOT = (Path(__file__).resolve().parent.parent.parent / "wiki_history").resolve()

mcp = FastMCP("wiki")


class SandboxError(ValueError):
    pass


class EntryNotFoundError(ValueError):
    pass


class AmbiguousEntryError(ValueError):
    pass


def _resolve(relative_path: str) -> Path:
    """Resolve a wiki-relative path and reject anything that escapes wiki/."""
    if not relative_path or relative_path.startswith(("/", "~")):
        raise SandboxError(f"invalid path: {relative_path!r}")
    candidate = (WIKI_ROOT / relative_path).resolve()
    if candidate != WIKI_ROOT and WIKI_ROOT not in candidate.parents:
        raise SandboxError(f"path escapes wiki root: {relative_path!r}")
    return candidate


def _read_lines(target: Path) -> list[str]:
    if not target.exists():
        return []
    return target.read_text(encoding="utf-8").splitlines()


def _write_lines(target: Path, lines: list[str]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    if text and not text.endswith("\n"):
        text += "\n"
    target.write_text(text, encoding="utf-8")


def _backup_before_overwrite(path: str, target: Path) -> None:
    """Snapshot the page's current content before it gets changed, so an
    agent mistake is always recoverable."""
    if not target.exists():
        return
    old_content = target.read_text(encoding="utf-8")
    if not old_content:
        return
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = WIKI_HISTORY_ROOT / path
    backup = backup.with_name(f"{backup.stem}.{timestamp}{backup.suffix}")
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_text(old_content, encoding="utf-8")


def _find_entry_bounds(lines: list[str], match: str) -> tuple[int, int]:
    """Locates the single top-level entry (a line starting with "- ") whose
    first line contains `match` (case-insensitive substring, matched only
    against each entry's own top-level line - never its indented
    sub-bullets, so an Enrichment line mentioning another title can't cause a
    false match). Returns [start, end) line indices for the whole block,
    including all of that entry's indented sub-lines, up to (but not
    including) the next top-level "- " entry, the next "#" heading, or EOF.
    Trailing blank lines are excluded from the block.

    Raises EntryNotFoundError / AmbiguousEntryError if zero or more than one
    entry matches - callers should surface this to the LLM rather than
    guessing.
    """
    match_lower = match.strip().lower()
    if not match_lower:
        raise ValueError("match must be a non-empty string")
    starts = [
        i
        for i, line in enumerate(lines)
        if line.startswith("- ") and match_lower in line.lower()
    ]
    if not starts:
        raise EntryNotFoundError(f"no entry found matching {match!r}")
    if len(starts) > 1:
        candidates = [lines[i] for i in starts]
        raise AmbiguousEntryError(
            f"{len(starts)} entries match {match!r}, use a more specific "
            f"match. Candidates: {candidates}"
        )
    start = starts[0]
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].startswith("- ") or lines[j].startswith("#"):
            end = j
            break
    while end > start + 1 and lines[end - 1].strip() == "":
        end -= 1
    return start, end


def _find_heading_bounds(lines: list[str], heading: str) -> tuple[int, int] | None:
    """Locates a "#... <heading>" line (case/whitespace-insensitive match on
    the heading text) and returns [start, end) - the heading line plus every
    line that belongs to that section, up to the next heading of the same or
    shallower level, or EOF. Returns None if no such heading exists."""
    heading_norm = heading.strip().lower()
    for i, line in enumerate(lines):
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m and m.group(2).strip().lower() == heading_norm:
            level = len(m.group(1))
            end = len(lines)
            for j in range(i + 1, len(lines)):
                m2 = re.match(r"^(#{1,6})\s+", lines[j])
                if m2 and len(m2.group(1)) <= level:
                    end = j
                    break
            return i, end
    return None


def _insert_entry(lines: list[str], entry_lines: list[str], heading: str) -> list[str]:
    """Returns *lines* with *entry_lines* inserted - at the end of the
    "## <heading>" section if given (creating that heading at the end of the
    file if it doesn't exist yet), or at the end of the file otherwise."""
    if heading:
        bounds = _find_heading_bounds(lines, heading)
        if bounds is None:
            new_lines = list(lines)
            if new_lines and new_lines[-1].strip():
                new_lines.append("")
            new_lines.append(f"## {heading}")
            new_lines.extend(entry_lines)
            return new_lines
        _, end = bounds
        insert_at = end
        while insert_at > 0 and lines[insert_at - 1].strip() == "":
            insert_at -= 1
        return lines[:insert_at] + entry_lines + lines[insert_at:]
    new_lines = list(lines)
    if new_lines and new_lines[-1].strip():
        new_lines.append("")
    new_lines.extend(entry_lines)
    return new_lines


@mcp.tool()
def list_pages() -> list[str]:
    """List every wiki page path (relative to wiki/), sorted."""
    return sorted(
        str(p.relative_to(WIKI_ROOT))
        for p in WIKI_ROOT.rglob("*.md")
        if p.is_file()
    )


@mcp.tool()
def read_page(path: str) -> str:
    """Read the full contents of a wiki page. `path` is relative to wiki/,
    e.g. 'movies/want_to_watch.md'. Returns '' if the page does not exist yet."""
    target = _resolve(path)
    if not target.exists():
        return ""
    return target.read_text(encoding="utf-8")


@mcp.tool()
def find_entry(path: str, match: str) -> str:
    """Returns the exact current text of the single top-level entry on `path`
    whose first line contains `match` (case-insensitive substring, matched
    against each entry's own top-level line only). Use this to see an
    entry's exact current text before calling update_entry - never retype an
    entry from memory. Raises an error if zero or more than one entry match."""
    target = _resolve(path)
    lines = _read_lines(target)
    start, end = _find_entry_bounds(lines, match)
    return "\n".join(lines[start:end])


@mcp.tool()
def append_entry(path: str, entry: str, heading: str = "") -> str:
    """Appends a new top-level entry to a wiki page WITHOUT touching any
    existing content - the safe way to file a brand-new movie/course/
    blogger/cashback item instead of read_page + write_page.

    `entry` must start with "- " (a top-level bullet); indented sub-lines
    under it (country/genre/rating, "- Enrichment: ...", etc.) are fine and
    expected. If `heading` is given (e.g. "ИИ и нейросети" on a topic-grouped
    page like courses/bloggers), the entry is appended at the end of that
    "## <heading>" section, creating the heading at the end of the file if
    it doesn't exist yet. Leave `heading` empty for flat list pages (movies,
    cashback).
    """
    entry = entry.strip("\n")
    if not entry.lstrip().startswith("- "):
        raise ValueError('entry must start with "- " (a top-level bullet)')
    target = _resolve(path)
    _backup_before_overwrite(path, target)
    lines = _read_lines(target)
    lines = _insert_entry(lines, entry.splitlines(), heading)
    _write_lines(target, lines)
    return f"appended entry to {path}"


@mcp.tool()
def update_entry(path: str, match: str, new_entry: str) -> str:
    """Replaces the single top-level entry on `path` whose first line
    contains `match` with `new_entry` in full, without touching any other
    entry on the page. Use this (after find_entry, if you need to see its
    exact current text) instead of read_page + write_page whenever you're
    correcting a field or otherwise rewriting one existing entry. Raises an
    error if zero or more than one entry match `match`."""
    target = _resolve(path)
    lines = _read_lines(target)
    start, end = _find_entry_bounds(lines, match)
    _backup_before_overwrite(path, target)
    new_lines = lines[:start] + new_entry.strip("\n").splitlines() + lines[end:]
    _write_lines(target, new_lines)
    return f"updated entry in {path}"


@mcp.tool()
def append_sub_line(path: str, match: str, line: str) -> str:
    """Appends one indented sub-bullet line (e.g. "  - Enrichment: IMDb 7.4 ·
    drama · France · 1996") right under the single top-level entry on `path`
    whose first line contains `match`, without touching that entry's
    existing lines or any other entry. This is the safe way to add an
    Enrichment/Комментарий line instead of read_page + write_page. `line` is
    auto-indented with two spaces if it doesn't already start with
    whitespace. Raises an error if zero or more than one entry match `match`."""
    target = _resolve(path)
    lines = _read_lines(target)
    start, end = _find_entry_bounds(lines, match)
    _backup_before_overwrite(path, target)
    clean_line = line.rstrip("\n")
    if not clean_line[:1].isspace():
        clean_line = "  " + clean_line
    new_lines = lines[:end] + [clean_line] + lines[end:]
    _write_lines(target, new_lines)
    return f"appended sub-line to entry in {path}"


@mcp.tool()
def move_entry(
    src_path: str,
    match: str,
    dest_path: str,
    new_entry: str = "",
    heading: str = "",
) -> str:
    """Atomically moves the single top-level entry on `src_path` whose first
    line contains `match` to `dest_path` (e.g. movies/want_to_watch.md ->
    movies/watched.md) - the safe way to implement SCHEMA.md's "move" rule,
    instead of read_page + write_page on both pages by hand (which risks
    silently dropping sibling entries on either page).

    If `new_entry` is given, it replaces the moved entry's text on the
    destination (e.g. to swap "добавлено ..." for "просмотрено ..." while
    keeping the rest); otherwise the entry's exact original text (including
    any Enrichment sub-lines) is carried over unchanged. `heading` works
    like in append_entry, for topic-grouped destination pages. Raises an
    error if zero or more than one entry on `src_path` match `match`."""
    src_target = _resolve(src_path)
    src_lines = _read_lines(src_target)
    start, end = _find_entry_bounds(src_lines, match)
    original_entry = src_lines[start:end]

    _backup_before_overwrite(src_path, src_target)
    _write_lines(src_target, src_lines[:start] + src_lines[end:])

    entry_lines = new_entry.strip("\n").splitlines() if new_entry else original_entry
    dest_target = _resolve(dest_path)
    _backup_before_overwrite(dest_path, dest_target)
    dest_lines = _read_lines(dest_target)
    dest_lines = _insert_entry(dest_lines, entry_lines, heading)
    _write_lines(dest_target, dest_lines)
    return f"moved entry from {src_path} to {dest_path}"


@mcp.tool()
def delete_entry(path: str, match: str) -> str:
    """Removes the single top-level entry on `path` whose first line contains
    `match`, including all of its sub-bullets, without touching anything
    else on the page. Returns the removed text. Raises an error if zero or
    more than one entry match `match`."""
    target = _resolve(path)
    lines = _read_lines(target)
    start, end = _find_entry_bounds(lines, match)
    removed = "\n".join(lines[start:end])
    _backup_before_overwrite(path, target)
    _write_lines(target, lines[:start] + lines[end:])
    return f"deleted entry from {path}:\n{removed}"


@mcp.tool()
def check_game(pattern: str) -> str:
    """Marks a puzzle in games/huzzle.md as solved ("- [ ]" -> "- [x]") by
    matching `pattern` (case-insensitive substring of the puzzle name, e.g.
    "Snow" matches "HZ 2-07 Cast Snow"; the "HZ N-NN" code prefix doesn't
    need to be included) against currently-UNSOLVED lines only.

    This is the ONLY supported way to edit games/huzzle.md - it's a closed
    catalog (see SCHEMA.md): no line is ever added, removed, or retyped by
    hand, so use this instead of read_page + write_page. Raises an error if
    no unsolved line matches, or if more than one does (be more specific).
    Returns the line as it now reads, checked off."""
    path = "games/huzzle.md"
    target = _resolve(path)
    lines = _read_lines(target)
    if not lines:
        raise EntryNotFoundError(f"{path} does not exist or is empty")
    pattern_lower = pattern.strip().lower()
    if not pattern_lower:
        raise ValueError("pattern must be a non-empty string")
    matches = [
        i
        for i, line in enumerate(lines)
        if line.strip().startswith("- [ ]") and pattern_lower in line.lower()
    ]
    if not matches:
        raise EntryNotFoundError(
            f"no unsolved puzzle matching {pattern!r} found in {path}"
        )
    if len(matches) > 1:
        raise AmbiguousEntryError(
            f"{len(matches)} unsolved puzzles match {pattern!r}, use a more "
            f"specific pattern. Candidates: {[lines[i].strip() for i in matches]}"
        )
    i = matches[0]
    _backup_before_overwrite(path, target)
    lines[i] = lines[i].replace("- [ ]", "- [x]", 1)
    _write_lines(target, lines)
    return lines[i].strip()


@mcp.tool()
def count_entries(path: str, heading: str = "") -> int:
    """Counts top-level "- " entries on `path` - the whole page, or (if
    `heading` is given) just the entries under that "## <heading>" section.
    Use this instead of counting bullets by eye when writing index.md
    summaries or answering "how many X do I have" - eyeballing a count from
    a page dump is exactly the kind of mistake an LLM tends to make."""
    target = _resolve(path)
    lines = _read_lines(target)
    if heading:
        bounds = _find_heading_bounds(lines, heading)
        if bounds is None:
            return 0
        start, end = bounds
        lines = lines[start:end]
    return sum(1 for line in lines if line.startswith("- "))


@mcp.tool()
def upsert_index_line(page: str, summary: str) -> str:
    """Sets index.md's one-line summary for `page` (e.g.
    "movies/want_to_watch.md") to `summary` (e.g. "3 movies, last added
    2026-07-06") - replacing the existing line for that page if present, or
    appending a new line at the end otherwise. Use this instead of
    read_page("index.md") + write_page("index.md", ...) so every other
    page's line is never at risk of being dropped."""
    page_path = "index.md"
    target = _resolve(page_path)
    lines = _read_lines(target)
    link_marker = f"[{page}]({page})"
    new_line = f"- {link_marker} — {summary}"
    _backup_before_overwrite(page_path, target)
    for i, line in enumerate(lines):
        if link_marker in line:
            lines[i] = new_line
            _write_lines(target, lines)
            return f"updated index.md line for {page}"
    lines.append(new_line)
    _write_lines(target, lines)
    return f"appended index.md line for {page}"


@mcp.tool()
def write_page(path: str, content: str) -> str:
    """Overwrite a wiki page with new full content. Creates parent dirs and
    the file if needed. `path` is relative to wiki/.

    LAST RESORT ONLY: prefer append_entry/update_entry/append_sub_line/
    move_entry/delete_entry/check_game/upsert_index_line for everything they
    can express - they can only ever touch the one entry/line/heading you
    name, so they can't accidentally drop unrelated content. Only reach for
    write_page for genuine full-page restructuring that those can't express
    (e.g. reorganizing every heading on a page at once). If you do use it,
    read_page the SAME page in this same turn first and double-check every
    existing entry you didn't mean to touch is still present in what you
    write back - caller is also responsible for updating index.md and
    calling append_log, per SCHEMA.md.
    """
    target = _resolve(path)
    _backup_before_overwrite(path, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"wrote {path} ({len(content)} chars)"


@mcp.tool()
def search_index(query: str) -> str:
    """Case-insensitive substring search over index.md — the intended first
    step for query_agent before opening individual pages."""
    index_text = read_page("index.md")
    hits = [line for line in index_text.splitlines() if query.lower() in line.lower()]
    return "\n".join(hits) if hits else "(no matches in index.md)"


@mcp.tool()
def append_log(action: str, page: str, detail: str) -> str:
    """Append one line to log.md. Never edits past entries. `action` is a
    short verb (ingest/move/reminder/expire), `page` the wiki page affected,
    `detail` a one-line human-readable summary."""
    safe_action = re.sub(r"\s+", " ", action.strip())
    safe_detail = re.sub(r"\s+", " ", detail.strip())
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    line = f"## [{timestamp}] {safe_action} | {page} | {safe_detail}\n"
    log_path = _resolve("log.md")
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line)
    return line.strip()


if __name__ == "__main__":
    mcp.run()
