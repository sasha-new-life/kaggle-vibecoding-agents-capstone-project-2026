"""Telegram reply language — wiki content stays in its original language."""

from __future__ import annotations

import os
from dataclasses import dataclass

_ENV_VAR = "BOT_RESPONSE_LANGUAGE"
_ALIASES = {
    "ru": "ru",
    "russian": "ru",
    "rus": "ru",
    "en": "en",
    "english": "en",
    "eng": "en",
}
_NAMES = {"ru": "Russian", "en": "English"}


def response_language_code() -> str:
    """``ru`` (default) or ``en``."""
    raw = os.environ.get(_ENV_VAR, "ru").strip().lower()
    return _ALIASES.get(raw, "ru")


def response_language_name() -> str:
    return _NAMES[response_language_code()]


def wiki_preserve_language_rule() -> str:
    """Instruction fragment: chat replies vs wiki writes."""
    lang = response_language_name()
    return (
        f"User-facing chat replies must be in {lang}. "
        "Wiki pages, append_log notes, index summaries, and enrichment lines "
        "written to the wiki must stay in their original language — never "
        "translate wiki files when writing them. When READING the wiki to "
        f"compose a chat reply, present content in {lang} (descriptions, "
        "genres, country names) and use canonical movie titles per rule 8 — "
        "do not copy Russian Kinopoisk/localized titles for English-language "
        "films into the chat."
    )


def user_reply_sentence_rule() -> str:
    lang = response_language_name()
    return f"Reply to the user with one short confirmation sentence in {lang}."


def synthesize_answer_rule() -> str:
    lang = response_language_name()
    return (
        f"Synthesize a concise answer in {lang}, citing which wiki page(s) it "
        "came from (e.g. \"according to movies/want_to_watch.md\")."
    )


def relay_final_reply_rule() -> str:
    lang = response_language_name()
    return f"final reply to the user verbatim (in {lang})"


@dataclass(frozen=True)
class BotStrings:
    done: str
    saved_screenshot: str
    game_default_title: str
    game_prompt: str
    game_stale_button: str
    game_other: str
    game_marking_done: str
    start_message: str
    processing_screenshot: str
    processing_wait: str
    error_processing: str
    rate_limited: str
    category_queries: dict[str, str]
    game_solved: str
    game_unsolved: str
    game_no_title: str
    game_not_found: str


_BOT_STRINGS: dict[str, BotStrings] = {
    "ru": BotStrings(
        done="Готово.",
        saved_screenshot="Сохранённый скриншот.",
        game_default_title="эта головоломка",
        game_prompt="Похоже на головоломку: {title}. Что сделать?",
        game_stale_button="Эта кнопка уже неактуальна — пришли скрин заново.",
        game_other="Окей, напиши текстом, что нужно сделать с этим скриншотом.",
        game_marking_done="Отмечаю как решённую...",
        start_message=(
            "Привет! Пришли скриншот (фильм/курс/кэшбек/блогер/головоломка) "
            "или нажми на категорию ниже, чтобы посмотреть, что уже сохранено."
        ),
        processing_screenshot="Обрабатываю скриншот…",
        processing_wait="Ещё обрабатываю предыдущий скриншот — подожди немного.",
        error_processing="Не удалось обработать скриншот. Попробуй ещё раз или отправь /start.",
        rate_limited=(
            "Сейчас модель перегружена (лимит запросов у провайдера). "
            "Подожди немного и попробуй ещё раз."
        ),
        category_queries={
            "💳 Cashback": "Сделай краткое саммари кэшбека в этом месяце.",
            "🎬 Films": (
                "Сделай краткое саммари сохранённых фильмов: список \"хочу "
                "посмотреть\" — подробно (как обычно), список \"просмотрено\" — "
                "БЕЗ подробностей, просто нумерованный список названий."
            ),
            "🧩 Games": "Сделай краткое саммари прогресса по играм Huzzle.",
            "📚 Education": (
                "Сделай краткое саммари сохранённых курсов и гайдов, "
                "сгруппированных по темам."
            ),
        },
        game_solved="уже решена ✅",
        game_unsolved="есть в списке, но ещё не решена",
        game_no_title="Не указано название головоломки.",
        game_not_found='Головоломка с названием, похожим на "{title}", не найдена в каталоге.',
    ),
    "en": BotStrings(
        done="Done.",
        saved_screenshot="Saved screenshot.",
        game_default_title="this puzzle",
        game_prompt="Looks like a puzzle: {title}. What should I do?",
        game_stale_button="This button is stale — please send the screenshot again.",
        game_other="OK, send a text message describing what to do with this screenshot.",
        game_marking_done="Marking as solved...",
        start_message=(
            "Hi! Send a screenshot (movie/course/cashback/blogger/puzzle) "
            "or tap a category below to see what you've saved."
        ),
        processing_screenshot="Processing screenshot…",
        processing_wait="Still processing the previous screenshot — please wait.",
        error_processing="Could not process the screenshot. Please try again or send /start.",
        rate_limited=(
            "The model provider is rate-limited right now. "
            "Please wait a moment and try again."
        ),
        category_queries={
            "💳 Cashback": "Give a brief summary of this month's cashback.",
            "🎬 Films": (
                "Give a brief summary of saved movies: the want-to-watch "
                "list in full detail (as usual), and the watched list "
                "WITHOUT details — just a plain numbered list of titles."
            ),
            "🧩 Games": "Give a brief summary of Huzzle puzzle progress.",
            "📚 Education": (
                "Give a brief summary of saved courses and guides, grouped by topic."
            ),
        },
        game_solved="already solved ✅",
        game_unsolved="in the catalog but not solved yet",
        game_no_title="No puzzle title provided.",
        game_not_found='No catalog entry matching "{title}".',
    ),
}


def bot_strings() -> BotStrings:
    return _BOT_STRINGS[response_language_code()]


def web_search_answer_language_clause() -> str:
    lang = response_language_name()
    return f"Answer concisely in {lang}"
