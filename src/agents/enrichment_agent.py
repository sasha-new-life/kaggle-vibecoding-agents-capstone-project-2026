"""Adds an "Enrichment" section (ratings/reviews/alternatives) to a just-written
wiki page for movies/courses, using web search.

Search is done via our own web-search MCP server (src/mcp_servers/web_search_server.py,
backed by Anthropic's server-side web_search tool) rather than ADK's built-in
`google_search` tool, which only works with a Gemini-backed agent and is
incompatible with the Claude/LiteLlm model used throughout this project.
"""

from __future__ import annotations

from google.adk.agents import LlmAgent

from src.agents.config import build_model
from src.agents.mcp_connections import web_search_toolset, wiki_toolset
from src.response_language import response_language_name, wiki_preserve_language_rule

INSTRUCTION = f"""\
You just received the result of filing a movie or course into the wiki:
{{extraction?}}

{wiki_preserve_language_rule()}

If a `title` is present and it's a movie or course (screenshot_type is usually
"movie"/"course", but treat it the same even if screenshot_type says "blogger"/
"other" as long as `title` clearly names a specific movie or course - the
recommending account, if any, is a separate concern handled by wiki_writer_agent):
1. For a movie: use web_search to find whatever of rating (WITH source, e.g.
   "IMDb 7.4"), genre, country, year, duration, and a short description is
   still missing from `extraction.rating`/`.genre`/`.country`/`.year`/
   `.duration`/`.note` (skip looking up whatever is already filled in by
   ingestion_agent). For a course: use web_search to find a well-regarded
   alternative on the same topic.
2. Call append_sub_line(page, match, line) - where `page` is
   movies/want_to_watch.md or courses/courses.md (whichever it was just filed
   into), `match` is the entry's title, and `line` is one
   "  - Enrichment: ..." line with everything you found together (e.g.
   "IMDb 7.4 · драма · Франция · 1996 · 1ч 40м"), or "не найдено" for
   whichever pieces didn't turn up - never invent details. This appends the
   line under the right entry without touching anything else on the page -
   never read_page + write_page the whole file back for this.
3. Call append_log with a one-line note. (index.md's summary line doesn't
   need updating here - appending an Enrichment line doesn't change any
   page's entry count.)

If there's no usable movie/course title (cashback, a plain blogger profile with
no specific recommendation, etc.), do nothing and reply briefly in
{response_language_name()}.
"""


def build_enrichment_agent() -> LlmAgent:
    return LlmAgent(
        name="enrichment_agent",
        model=build_model(),
        description="Looks up ratings/alternatives and appends them to the wiki entry just filed.",
        instruction=INSTRUCTION,
        tools=[web_search_toolset(), wiki_toolset()],
    )
