"""Agent skill: on-demand search for a better-rated course alternative.

Unlike the other three skills this needs live web search, so it's built as a
tiny single-purpose sub-agent wrapped as a tool (google.adk.tools.AgentTool),
rather than a pure Python function. It's reused by query_agent to answer "is
there a better course?" on demand, separately from the automatic enrichment
done at ingest time. Search goes through our own web-search MCP server
(src/mcp_servers/web_search_server.py) since ADK's built-in `google_search`
tool only works with a Gemini backend.
"""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.tools import AgentTool

from src.agents.config import build_model
from src.agents.mcp_connections import web_search_toolset
from src.response_language import response_language_name, wiki_preserve_language_rule


def _instruction() -> str:
    lang = response_language_name()
    return f"""\
You are given a course title and topic. Use the web_search tool to find a more
highly-regarded alternative covering the same topic.

{wiki_preserve_language_rule()}

Reply in {lang} with either one alternative + one-line reason it's better, or
say that no clearly better alternative was found. Never invent a course that
doesn't show up in search results.
"""


def build_course_alternative_tool() -> AgentTool:
    finder = LlmAgent(
        name="course_alternative_finder",
        model=build_model(),
        description="Finds a better-rated alternative to a given course, via web search.",
        instruction=_instruction(),
        tools=[web_search_toolset()],
    )
    return AgentTool(agent=finder)
