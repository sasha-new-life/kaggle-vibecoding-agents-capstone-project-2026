"""Proactively checks whether the current month's cashback page is missing
banks the user normally reports, per wiki/SCHEMA.md's expiry rule. Returns
plain text to send to the user, or None if nothing is missing.

The actual comparison is delegated to the expiry_check *skill*
(src/skills/expiry_check_skill.py) - a small deterministic function - so this
agent's only job is to call it and phrase a natural message, rather than
re-deriving the comparison logic itself on every run.
"""

from __future__ import annotations

import datetime

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.genai import types

from src.agents.config import build_model
from src.agents.mcp_connections import web_search_toolset
from src.response_language import response_language_name, wiki_preserve_language_rule
from src.skills.expiry_check_skill import expiry_check

APP_NAME = "saved-wiki-agent-reminder"

INSTRUCTION = f"""\
Call the expiry_check tool with no arguments to see which cashback banks are
missing for the current month.

{wiki_preserve_language_rule()}

- If missing_banks is empty, respond with exactly: NOTHING_MISSING
- Otherwise respond with one short message in {response_language_name()} asking
  the user to send cashback screenshots for exactly the missing banks,
  mentioning the month.
"""


def build_reminder_agent() -> LlmAgent:
    return LlmAgent(
        name="reminder_agent",
        model=build_model(),
        description="Checks for missing current-month cashback banks and drafts a nudge.",
        instruction=INSTRUCTION,
        tools=[expiry_check, web_search_toolset()],
    )


async def check_missing_cashback() -> str | None:
    """Runs the reminder agent once. Returns a message to send, or None."""
    today = datetime.date.today().isoformat()
    runner = InMemoryRunner(agent=build_reminder_agent(), app_name=APP_NAME)
    session = await runner.session_service.create_session(
        app_name=APP_NAME, user_id="owner", session_id=f"reminder-{today}"
    )
    content = types.Content(
        role="user", parts=[types.Part(text=f"Today's date: {today}")]
    )
    final_text = ""
    async for event in runner.run_async(
        user_id="owner", session_id=session.id, new_message=content
    ):
        if event.content and event.content.parts:
            texts = [p.text for p in event.content.parts if p.text]
            if texts:
                final_text = "\n".join(texts)
    if "NOTHING_MISSING" in final_text:
        return None
    return final_text or None
