"""Shared factories for connecting ADK agents to our local MCP servers.

Every agent that needs to touch the wiki gets its own McpToolset instance
(ADK spawns one stdio subprocess per toolset) pointed at the same
wiki_server.py — that script is the single sandboxed choke point for all
wiki reads/writes (see src/mcp_servers/wiki_server.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

from google.adk.tools import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from mcp import StdioServerParameters
from mcp.client.stdio import get_default_environment

from src.llm_config import copy_llm_env

_WIKI_SERVER = Path(__file__).resolve().parent.parent / "mcp_servers" / "wiki_server.py"
_WEB_SEARCH_SERVER = (
    Path(__file__).resolve().parent.parent / "mcp_servers" / "web_search_server.py"
)


def wiki_toolset() -> McpToolset:
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable,
                args=[str(_WIKI_SERVER)],
            ),
            timeout=30,
        )
    )


def web_search_toolset() -> McpToolset:
    # mcp's stdio client only inherits a safe allowlist (HOME/PATH/USER/...) by
    # default, not the full parent environment - secrets like API keys must be
    # passed through explicitly.
    env = copy_llm_env(get_default_environment())
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable,
                args=[str(_WEB_SEARCH_SERVER)],
                env=env,
            ),
            timeout=30,
        )
    )
