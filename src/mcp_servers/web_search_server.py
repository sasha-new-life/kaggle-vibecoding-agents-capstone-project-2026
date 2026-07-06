"""MCP server that exposes web search as a single tool.

Anthropic provider: uses Anthropic's server-side web_search tool.
OpenAI provider: fetches DuckDuckGo snippets and synthesizes an answer via LiteLLM
(compatible with custom endpoints via LLM_API_BASE).
"""

from __future__ import annotations

import re
import sys
from html import unescape
from pathlib import Path

import anthropic
import httpx
import litellm
from mcp.server.fastmcp import FastMCP

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.llm_config import (  # noqa: E402
    litellm_completion_kwargs,
    llm_num_retries,
    llm_provider,
    web_search_litellm_model,
)
from src.response_language import web_search_answer_language_clause  # noqa: E402

mcp = FastMCP("web_search")

_DDG_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; saved-wiki-agent/0.1)",
}


def _anthropic_web_search(query: str) -> str:
    lang_clause = web_search_answer_language_clause()
    model = web_search_litellm_model().split("/", 1)[-1]
    client = anthropic.Anthropic(max_retries=llm_num_retries())
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        # Haiku 4.5 doesn't support the dynamic-filtering web_search_20260209
        # variant (Opus 4.6+/Sonnet 4.6+ only) - use the basic variant instead.
        tools=[{"type": "web_search_20250305", "name": "web_search"}],
        messages=[
            {
                "role": "user",
                "content": (
                    f"Search the web and {lang_clause} (a few sentences, "
                    f"cite sources by name): {query}"
                ),
            }
        ],
    )
    texts = [block.text for block in response.content if block.type == "text"]
    return "\n".join(texts) if texts else "(search returned no answer)"


def _fetch_ddg_snippets(query: str, *, max_results: int = 5) -> str:
    response = httpx.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query},
        headers=_DDG_HEADERS,
        follow_redirects=True,
        timeout=20.0,
    )
    response.raise_for_status()

    titles = re.findall(r'class="result__a"[^>]*>(.*?)</a>', response.text, re.DOTALL)
    snippets = re.findall(
        r'class="result__snippet"[^>]*>(.*?)</(?:td|a|span)>',
        response.text,
        re.DOTALL,
    )

    lines: list[str] = []
    for index, title in enumerate(titles[:max_results]):
        clean_title = unescape(re.sub(r"<[^>]+>", "", title)).strip()
        clean_snippet = ""
        if index < len(snippets):
            clean_snippet = unescape(re.sub(r"<[^>]+>", "", snippets[index])).strip()
        if clean_title:
            lines.append(f"- {clean_title}: {clean_snippet}".rstrip(": "))

    return "\n".join(lines) if lines else "(no results in search output)"


def _openai_web_search(query: str) -> str:
    lang_clause = web_search_answer_language_clause()
    snippets = _fetch_ddg_snippets(query)
    response = litellm.completion(
        model=web_search_litellm_model(),
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": (
                    f"Use the search snippets below and {lang_clause} "
                    "(a few sentences, cite sources by name). If the snippets are "
                    "insufficient, say what is missing instead of inventing facts.\n\n"
                    f"Search snippets:\n{snippets}\n\nQuestion: {query}"
                ),
            }
        ],
        **litellm_completion_kwargs(),
    )
    content = response.choices[0].message.content
    if isinstance(content, str) and content.strip():
        return content.strip()
    return "(search returned no answer)"


@mcp.tool()
def web_search(query: str) -> str:
    """Search the web and return a concise, synthesized answer with sources.

    Args:
      query: what to look up, e.g. a movie title for ratings, or a course
        topic for alternatives.
    """
    if llm_provider() == "openai":
        return _openai_web_search(query)
    return _anthropic_web_search(query)


if __name__ == "__main__":
    mcp.run()
