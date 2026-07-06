"""Telegram interface: thin layer that does access control, turns incoming
photos/text into an ADK `types.Content`, and relays the orchestrator's final
reply back to the user. All actual logic lives in src/agents/orchestrator.py.
"""

from __future__ import annotations

import asyncio
import datetime
import functools
import json
import logging
import uuid
from pathlib import Path

import anthropic
import openai
from google.adk.runners import InMemoryRunner, Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types
from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    ReplyKeyboardMarkup,
    Update,
)
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from src.agents.ingestion_agent import build_ingestion_agent
from src.agents.orchestrator import build_orchestrator, build_post_extraction_pipeline
from src.agents.reminder_agent import check_missing_cashback
from src.response_language import BotStrings, bot_strings
from src.security.access_control import is_authorized, owner_chat_id
from src.skills.games_progress_skill import games_check

logger = logging.getLogger(__name__)

APP_NAME = "saved-wiki-agent"
USER_ID = "owner"
SESSION_ID = "owner-main-session"
# Keeps the last N top-level exchanges (grouped by Event.invocation_id, so a
# multi-step tool-call sequence from one exchange is never split mid-way -
# an orphaned tool_use/tool_result would make the next LLM call invalid)
# so multi-turn follow-ups ("а второй фильм?") keep working, without letting
# the session grow forever. Screenshots' raw image bytes never end up in this
# session in the first place (see _classify_screenshot/_file_extraction), so
# this only bounds ordinary text history, not images.
MAX_SESSION_INVOCATIONS = 8
REMINDER_INTERVAL_SECONDS = 6 * 60 * 60  # check 4x/day; cheap, and month boundaries are rare
RAW_DIR = Path(__file__).resolve().parent.parent.parent / "raw"

# Category shortcut buttons — shown on /start and kept attached to every
# bot reply afterwards, so it's always visible by default.
CATEGORY_KEYBOARD = ReplyKeyboardMarkup(
    [
        ["💳 Cashback", "🎬 Films"],
        ["🧩 Games", "📚 Education"],
    ],
    resize_keyboard=True,
)

# Shown when a screenshot classifies as a game/puzzle - the ingest pipeline
# doesn't run automatically for games, since "already completed" and "just
# checking if I own this" require different (and for the second, read-only)
# handling. Callback data is matched by on_game_callback (pattern "^game:").
GAME_ACTION_KEYBOARD = InlineKeyboardMarkup(
    [
        [InlineKeyboardButton("✅ Already completed", callback_data="game:done")],
        [InlineKeyboardButton("🔍 Check if I have it", callback_data="game:check")],
        [InlineKeyboardButton("💬 Something else", callback_data="game:other")],
    ]
)


_RATE_LIMIT_ERRORS = (openai.RateLimitError, anthropic.RateLimitError)


def _error_reply_text(exc: BaseException | None, ui: BotStrings) -> str:
    """Picks a friendlier message for provider rate limits (retries are
    already attempted by litellm/the SDK - this only fires once those are
    exhausted) instead of the generic "couldn't process" copy."""
    if isinstance(exc, _RATE_LIMIT_ERRORS):
        return ui.rate_limited
    return ui.error_processing


class Bot:
    def __init__(self, telegram_token: str):
        self.runner = InMemoryRunner(agent=build_orchestrator(), app_name=APP_NAME)
        # Shares self.runner's session_service so wiki writes made here still
        # land in the same session store, but runs a smaller agent tree that
        # skips ingestion_agent's vision call entirely (see _file_extraction).
        self._post_extraction_runner = Runner(
            app_name=APP_NAME,
            agent=build_post_extraction_pipeline(),
            session_service=self.runner.session_service,
        )
        self._pending_game: dict | None = None
        self._photo_lock = asyncio.Lock()
        self.app = Application.builder().token(telegram_token).build()
        self.app.add_error_handler(self.on_error)
        self.app.add_handler(CommandHandler("start", self.on_start))
        self.app.add_handler(MessageHandler(filters.PHOTO, self.on_photo))
        self.app.add_handler(
            MessageHandler(filters.Document.IMAGE, self.on_document_image)
        )
        self.app.add_handler(
            CallbackQueryHandler(self.on_game_callback, pattern="^game:")
        )
        self.app.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, self.on_text)
        )
        if self.app.job_queue is not None:
            self.app.job_queue.run_repeating(
                self.on_reminder_tick, interval=REMINDER_INTERVAL_SECONDS, first=10
            )

    async def on_error(
        self, update: object, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        logger.exception("Telegram handler error", exc_info=context.error)
        if isinstance(update, Update) and update.effective_message:
            try:
                await update.effective_message.reply_text(
                    _error_reply_text(context.error, bot_strings())
                )
            except Exception:
                logger.exception("Failed to send error reply")

    async def _classify_screenshot(self, image_bytes: bytes, caption: str, today: str) -> dict:
        """Runs only ingestion_agent (no wiki writes) to decide screenshot_type
        before choosing how to handle it - used to detect "game" screenshots,
        which need a user choice instead of an automatic wiki write."""
        classify_app = f"{APP_NAME}-classify"
        runner = InMemoryRunner(agent=build_ingestion_agent(), app_name=classify_app)
        session = await runner.session_service.create_session(
            app_name=classify_app, user_id=USER_ID, session_id=f"classify-{uuid.uuid4().hex}"
        )
        content = types.Content(
            role="user",
            parts=[
                types.Part(text=f"{caption}\nToday's date: {today}"),
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            ],
        )
        final_text = "{}"
        async for event in runner.run_async(
            user_id=USER_ID, session_id=session.id, new_message=content
        ):
            if event.content and event.content.parts:
                texts = [p.text for p in event.content.parts if p.text]
                if texts:
                    final_text = "\n".join(texts)
        try:
            return json.loads(final_text)
        except json.JSONDecodeError:
            return {}

    @staticmethod
    async def _ensure_session(session_service) -> None:
        existing = await session_service.get_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
        )
        if existing is None:
            await session_service.create_session(
                app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID
            )

    @staticmethod
    async def _trim_session_history(session_service) -> None:
        """Drops the oldest complete exchanges once the session has more than
        MAX_SESSION_INVOCATIONS of them, so ordinary text history (captions,
        extraction JSON, replies) doesn't grow without bound over the bot's
        lifetime, while keeping enough recent turns for multi-turn follow-ups
        to keep working.

        Only implemented for InMemorySessionService (the only session backend
        this bot uses) - reaches into its internal store because the public
        get_session()/create_session() API only ever hands back copies, with
        no supported "trim in place" call for the in-memory backend.
        """
        if not isinstance(session_service, InMemorySessionService):
            return
        session = session_service.sessions.get(APP_NAME, {}).get(USER_ID, {}).get(
            SESSION_ID
        )
        if session is None:
            return
        invocation_ids = list(dict.fromkeys(e.invocation_id for e in session.events))
        if len(invocation_ids) <= MAX_SESSION_INVOCATIONS:
            return
        keep_ids = set(invocation_ids[-MAX_SESSION_INVOCATIONS:])
        session.events = [e for e in session.events if e.invocation_id in keep_ids]

    async def _run_and_reply(
        self,
        reply_fn,
        content: types.Content,
        runner: InMemoryRunner | Runner | None = None,
    ) -> None:
        """Runs *content* through *runner* (defaults to the main orchestrator)
        in the shared persistent session, then trims it (see
        _trim_session_history) and relays the final reply."""
        active_runner = runner or self.runner
        await self._ensure_session(active_runner.session_service)
        ui = bot_strings()
        final_text = None
        async for event in active_runner.run_async(
            user_id=USER_ID, session_id=SESSION_ID, new_message=content
        ):
            if event.content and event.content.parts:
                text_parts = [p.text for p in event.content.parts if p.text]
                if text_parts:
                    final_text = "\n".join(text_parts)
        await self._trim_session_history(active_runner.session_service)
        await self._send_markdown(
            reply_fn,
            final_text or ui.done,
            reply_markup=CATEGORY_KEYBOARD,
        )

    async def _file_extraction(
        self,
        reply_fn,
        extraction: dict,
        caption: str,
        today: str,
        source_id: str,
    ) -> None:
        """Files an extraction that ingestion_agent already produced (see
        _classify_screenshot) into the wiki via build_post_extraction_pipeline,
        without sending the screenshot's image through the vision model a
        second time - the image was only needed for classification, and every
        field the rest of the pipeline needs is already in *extraction*."""
        content = types.Content(
            role="user",
            parts=[
                types.Part(
                    text=(
                        f"{caption}\nToday's date: {today}\n"
                        "Source id (use this verbatim as the source in wiki "
                        f"entries): raw/{source_id}\n"
                        "Structured extraction (already classified from the "
                        "screenshot - there is no image attached to this "
                        "message, use these fields as-is):\n"
                        f"{json.dumps(extraction, ensure_ascii=False)}"
                    )
                ),
            ],
        )
        await self._run_and_reply(
            reply_fn,
            content,
            runner=self._post_extraction_runner,
        )

    @staticmethod
    async def _send_markdown(send_fn, text: str, **kwargs) -> None:
        # Agent replies use light markdown (**bold**, "- " lists); Telegram
        # only renders it if a parse_mode is set. Legacy Markdown is more
        # forgiving than MarkdownV2, but LLM output can still contain
        # unbalanced markers - fall back to plain text rather than erroring.
        try:
            await send_fn(text, parse_mode=ParseMode.MARKDOWN, **kwargs)
        except BadRequest:
            kwargs.pop("parse_mode", None)
            await send_fn(text, **kwargs)

    async def on_document_image(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        await self.on_photo(update, context)

    async def on_photo(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not is_authorized(update.effective_chat.id):
            return
        chat_id = update.effective_chat.id
        ui = bot_strings()

        if self._photo_lock.locked():
            await update.message.reply_text(ui.processing_wait)
            return

        status = await update.message.reply_text(ui.processing_screenshot)
        try:
            async with self._photo_lock:
                await context.bot.send_chat_action(
                    chat_id=chat_id, action=ChatAction.TYPING
                )
                image_bytes, caption = await self._download_image(update, context, ui)
                today = datetime.date.today().isoformat()

                source_id = (
                    f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_"
                    f"{uuid.uuid4().hex[:8]}"
                )
                source_dir = RAW_DIR / source_id
                source_dir.mkdir(parents=True, exist_ok=True)
                (source_dir / "original.jpg").write_bytes(image_bytes)

                extraction = await self._classify_screenshot(image_bytes, caption, today)
                if extraction.get("screenshot_type") == "game":
                    self._pending_game = {
                        "extraction": extraction,
                        "caption": caption,
                        "today": today,
                        "source_id": source_id,
                        "title": extraction.get("title", ""),
                    }
                    title = extraction.get("title") or ui.game_default_title
                    await status.delete()
                    await update.message.reply_text(
                        ui.game_prompt.format(title=title),
                        reply_markup=GAME_ACTION_KEYBOARD,
                    )
                    return

                # extraction already came from a real vision call above -
                # file it directly instead of re-sending the same image
                # through ingestion_agent a second time.
                await self._file_extraction(
                    update.message.reply_text, extraction, caption, today, source_id
                )
            await status.delete()
        except Exception as exc:
            logger.exception("Screenshot processing failed")
            reply_text = _error_reply_text(exc, ui)
            try:
                await status.edit_text(reply_text)
            except BadRequest:
                await update.message.reply_text(reply_text)

    @staticmethod
    async def _download_image(
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        ui: BotStrings,
    ) -> tuple[bytes, str]:
        message = update.message
        if message.photo:
            photo = message.photo[-1]
            tg_file = await context.bot.get_file(photo.file_id)
        elif message.document and message.document.mime_type:
            tg_file = await context.bot.get_file(message.document.file_id)
        else:
            raise ValueError("no image in message")
        image_bytes = bytes(await tg_file.download_as_bytearray())
        caption = message.caption or ui.saved_screenshot
        return image_bytes, caption

    async def on_game_callback(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        ui = bot_strings()
        query = update.callback_query
        if not is_authorized(query.from_user.id):
            await query.answer()
            return
        await query.answer()

        pending = self._pending_game
        self._pending_game = None
        if pending is None:
            await query.edit_message_text(ui.game_stale_button)
            return

        if query.data == "game:check":
            # Read-only: just report whether it's already in the catalog/solved,
            # never writes to the wiki - for "should I buy this?" in a shop.
            await query.edit_message_text(games_check(pending["title"]))
            return

        if query.data == "game:other":
            await query.edit_message_text(ui.game_other)
            return

        # game:done - file the extraction from the original classification
        # call (on_photo already ran ingestion_agent's vision call once;
        # no need to re-send the same image through it again here).
        await query.edit_message_text(ui.game_marking_done)
        await self._file_extraction(
            query.message.reply_text,
            pending["extraction"],
            pending["caption"],
            pending["today"],
            pending["source_id"],
        )

    async def on_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not is_authorized(update.effective_chat.id):
            return
        await update.message.reply_text(
            bot_strings().start_message,
            reply_markup=CATEGORY_KEYBOARD,
        )

    async def on_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not is_authorized(update.effective_chat.id):
            return
        today = datetime.date.today().isoformat()
        ui = bot_strings()
        text = ui.category_queries.get(update.message.text, update.message.text)
        content = types.Content(
            role="user",
            parts=[types.Part(text=f"{text}\nToday's date: {today}")],
        )
        await self._run_and_reply(update.message.reply_text, content)

    async def on_reminder_tick(self, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = await check_missing_cashback()
        if message:
            send_fn = functools.partial(
                context.bot.send_message, chat_id=owner_chat_id()
            )
            await self._send_markdown(
                lambda text, **kw: send_fn(text=text, **kw), message
            )

    def run(self) -> None:
        self.app.run_polling()
