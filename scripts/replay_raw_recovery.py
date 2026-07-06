"""One-off recovery script: replays every screenshot saved under raw/ through
the real ingest pipeline (ingestion_agent -> wiki_writer_agent ->
enrichment_agent), exactly like on_photo() does for a live Telegram message.

Why this exists: write_page() in src/mcp_servers/wiki_server.py fully
overwrites a page, and the merge-old-with-new step is entirely up to the LLM
agent. When it drops previously-read content, the rest of the page is
silently lost. wiki_writer_agent already dedupes by title (movies/courses) or
bank+category (cashback), so replaying every screenshot is safe: pages that
are already correct are left alone (or trivially re-confirmed), while pages
missing an entry get it filed again from the original image - not guessed.

Cashback and game screenshots are skipped: those pages are already known-good
and re-running the game rule in particular could incorrectly flip a checkbox
that the user never confirmed as "done" via the normal Telegram button flow.

Usage: .venv/bin/python scripts/replay_raw_recovery.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("replay_raw_recovery")

from google.adk.agents import SequentialAgent  # noqa: E402
from google.adk.runners import InMemoryRunner  # noqa: E402
from google.genai import types  # noqa: E402

from src.agents.enrichment_agent import build_enrichment_agent  # noqa: E402
from src.agents.ingestion_agent import build_ingestion_agent  # noqa: E402
from src.agents.wiki_writer_agent import build_wiki_writer_agent  # noqa: E402
from src.llm_config import require_llm_api_key  # noqa: E402

RAW_DIR = Path(__file__).resolve().parent.parent / "raw"
APP_NAME = "wiki-recovery"
USER_ID = "owner"
DEFAULT_CAPTION = "Сохранённый скриншот."
SKIP_TYPES = {"cashback", "game"}


def _today_from_source_id(source_id: str) -> str:
    date_part = source_id.split("_", 1)[0]
    return f"{date_part[0:4]}-{date_part[4:6]}-{date_part[6:8]}"


async def _run(agent, app_name: str, content: types.Content) -> str:
    runner = InMemoryRunner(agent=agent, app_name=app_name)
    session = await runner.session_service.create_session(
        app_name=app_name, user_id=USER_ID, session_id=f"{app_name}-{uuid.uuid4().hex}"
    )
    final_text = ""
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session.id, new_message=content
    ):
        if event.content and event.content.parts:
            texts = [p.text for p in event.content.parts if p.text]
            if texts:
                final_text = "\n".join(texts)
    return final_text


async def classify(image_bytes: bytes, caption: str, today: str) -> dict:
    content = types.Content(
        role="user",
        parts=[
            types.Part(text=f"{caption}\nToday's date: {today}"),
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
        ],
    )
    raw = await _run(build_ingestion_agent(), f"{APP_NAME}-classify", content)
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}


async def ingest(image_bytes: bytes, caption: str, today: str, source_id: str) -> str:
    pipeline = SequentialAgent(
        name="ingest_pipeline",
        sub_agents=[
            build_ingestion_agent(),
            build_wiki_writer_agent(name="wiki_writer_ingest"),
            build_enrichment_agent(),
        ],
    )
    content = types.Content(
        role="user",
        parts=[
            types.Part(
                text=(
                    f"{caption}\nToday's date: {today}\n"
                    "Source id (use this verbatim as the source in wiki "
                    f"entries): raw/{source_id}"
                )
            ),
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
        ],
    )
    return await _run(pipeline, f"{APP_NAME}-ingest", content)


async def rebuild_index() -> str:
    instruction = (
        "Call list_pages, then read_page for every page except index.md and "
        "log.md. Rewrite index.md from scratch with one accurate summary line "
        "per existing page (count of entries + last-added date), per the "
        "format in SCHEMA.md. Do not add, remove, or change anything in the "
        "pages themselves - only rebuild index.md's own content. When done, "
        "call append_log with action 'fix' and a short detail describing that "
        "index.md was rebuilt after a data-loss recovery pass."
    )
    content = types.Content(role="user", parts=[types.Part(text=instruction)])
    return await _run(build_wiki_writer_agent(name="index_rebuild"), f"{APP_NAME}-index", content)


async def main() -> None:
    require_llm_api_key()
    folders = sorted(p for p in RAW_DIR.iterdir() if p.is_dir())
    logger.info("Found %d raw screenshots", len(folders))

    for i, folder in enumerate(folders, start=1):
        image_path = folder / "original.jpg"
        if not image_path.exists():
            logger.warning("[%d/%d] %s: skip, no original.jpg", i, len(folders), folder.name)
            continue

        source_id = folder.name
        today = _today_from_source_id(source_id)
        image_bytes = image_path.read_bytes()

        extraction = await classify(image_bytes, DEFAULT_CAPTION, today)
        stype = extraction.get("screenshot_type", "")
        if stype in SKIP_TYPES:
            logger.info("[%d/%d] %s: skip (%s)", i, len(folders), source_id, stype)
            continue

        logger.info(
            "[%d/%d] %s: ingesting (%s) title=%r",
            i, len(folders), source_id, stype, extraction.get("title"),
        )
        try:
            result = await ingest(image_bytes, DEFAULT_CAPTION, today, source_id)
        except Exception:
            logger.exception("[%d/%d] %s: ingest failed", i, len(folders), source_id)
            continue
        logger.info("[%d/%d] %s: done -> %s", i, len(folders), source_id, result[:200])

    logger.info("Rebuilding index.md...")
    result = await rebuild_index()
    logger.info("index.md rebuild done -> %s", result[:300])


if __name__ == "__main__":
    asyncio.run(main())
