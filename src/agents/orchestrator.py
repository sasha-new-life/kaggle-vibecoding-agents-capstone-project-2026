"""Root multi-agent orchestrator (ADK).

Tree:
  orchestrator (LlmAgent, routes by transfer_to_agent)
    - ingest_pipeline (SequentialAgent): ingestion_agent -> wiki_writer_agent -> enrichment_agent
    - action_writer (LlmAgent, a second wiki_writer_agent instance): explicit
      text actions like "I watched Dune 2" that don't start from a screenshot
    - query_agent: answers questions by reading the wiki

ADK auto-generates a transfer_to_agent tool for the root agent from its
sub_agents' `description`s, so orchestrator's own instruction only needs to
describe *when* to hand off, not *how*.
"""

from __future__ import annotations

from google.adk.agents import LlmAgent, SequentialAgent

from src.agents.config import build_model
from src.agents.enrichment_agent import build_enrichment_agent
from src.agents.ingestion_agent import build_ingestion_agent
from src.agents.query_agent import build_query_agent
from src.agents.wiki_writer_agent import build_wiki_writer_agent
from src.response_language import relay_final_reply_rule, wiki_preserve_language_rule

ORCHESTRATOR_INSTRUCTION = f"""\
You route each incoming message to exactly one sub-agent, then relay its
{relay_final_reply_rule()}.

{wiki_preserve_language_rule()}

- The message contains an image/screenshot -> transfer to ingest_pipeline.
- The message is a plain-language action about existing entries (e.g.
  "посмотрела Дюну", "удали курс про Figma", "я купила билет") -> transfer to
  action_writer.
- Everything else - a question about saved content ("какие фильмы я
  сохранила", "кэшбек на этот месяц"), an explicit request to search/look
  something up on the web (which can be about ANY topic, not just what's in
  the wiki - e.g. "найди в интернете МСС-коды категории развлечения у Сбера"),
  or any other question/request -> transfer to query_agent. query_agent has
  its own web_search tool for exactly this. Default to query_agent whenever a
  message isn't clearly an ingest or an action.

Never try to answer directly yourself, call wiki/web tools yourself, or
refuse on the grounds that "only" query_agent could do it - always delegate,
even for requests that sound outside the wiki's scope.
"""


def build_post_extraction_pipeline() -> SequentialAgent:
    """Files an ExtractionResult that was already produced by a prior
    ingestion_agent call into the wiki, and enriches it - same two steps as
    ingest_pipeline, minus the classification step.

    Used by telegram_bot.py when it already ran ingestion_agent once (to
    decide whether a screenshot is a "game", which needs a different, manual
    UX flow) - without this, that same screenshot's image would be sent
    through the vision model a second time for no reason when the pipeline
    below re-classified it from scratch. Callers must seed the session's
    state with `extraction` (the dict ingestion_agent would have produced)
    before running this agent, since there's no ingestion_agent step here to
    populate it via output_key.
    """
    return SequentialAgent(
        name="ingest_after_extraction",
        description=(
            "Files an already-classified screenshot extraction into the wiki "
            "and enriches it (skips re-classifying the image)."
        ),
        sub_agents=[
            build_wiki_writer_agent(name="wiki_writer_post_extraction"),
            build_enrichment_agent(),
        ],
    )


def build_orchestrator() -> LlmAgent:
    ingest_pipeline = SequentialAgent(
        name="ingest_pipeline",
        description=(
            "Full pipeline for a newly-sent screenshot: extract structured data, "
            "file it into the wiki, and enrich it with ratings/alternatives."
        ),
        sub_agents=[
            build_ingestion_agent(),
            build_wiki_writer_agent(name="wiki_writer_ingest"),
            build_enrichment_agent(),
        ],
    )
    action_writer = build_wiki_writer_agent(name="action_writer")
    action_writer.description = (
        "Applies an explicit user instruction about existing wiki entries "
        "(mark watched, delete, correct a field, etc.)."
    )
    query_agent = build_query_agent()

    return LlmAgent(
        name="orchestrator",
        model=build_model(),
        description="Routes each message to the right specialist sub-agent.",
        instruction=ORCHESTRATOR_INSTRUCTION,
        sub_agents=[ingest_pipeline, action_writer, query_agent],
    )
