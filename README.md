# saved-wiki-agent

Telegram-бот, который превращает поток скриншотов (фильмы/курсы/блогеры/кэшбек),
которые вы себе сохраняете, в живую markdown-вики — по концепции
["LLM wiki"](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
Andrej Karpathy: не эмбеддинги и векторный поиск, а агент, который сам читает
источник, извлекает данные и **интегрирует** их в существующие страницы вики
(`wiki/`), поддерживая каталог (`wiki/index.md`) и журнал изменений
(`wiki/log.md`).

Сделано для Kaggle "AI Agents: Intensive Vibe Coding Capstone".
Демонстрируемые концепции курса — см. `SUBMISSION.md`.

## Быстрый старт

```bash
uv sync
cp .env.example .env   # впиши API key, TELEGRAM_BOT_TOKEN, OWNER_CHAT_ID
uv run python scripts/run_bot.py
```

Агенты работают через ADK's `LiteLlm` (не Gemini). По умолчанию — Claude Haiku 4.5
(`ANTHROPIC_API_KEY`). Для OpenAI-совместимого API задай `LLM_PROVIDER=openai`,
`OPENAI_API_KEY` и при необходимости `LLM_API_BASE` (кастомный эндпоинт).
Язык ответов в Telegram: `BOT_RESPONSE_LANGUAGE=ru` (по умолчанию) или `en`.
Вики и её содержимое остаются на языке оригинала.

Дальше просто пиши/пересылай боту скриншоты и вопросы в Telegram.

## Структура

- `wiki/` — сама вики: в репозитории лежит только `SCHEMA.md` (правила
  поддержания) — `index.md` (каталог), `log.md` (журнал) и страницы по
  категориям (`movies/`, `courses/`, `bloggers/`, `cashback/`, `games/`) это
  личные данные пользователя, они не в гите и создаются автоматически при
  первом использовании бота.
- `raw/` — неизменяемые исходные скриншоты и извлечённые из них JSON (не в гите).
- `src/mcp_servers/wiki_server.py` — MCP-сервер, единственная точка доступа к
  вики (сэндбокс на директорию `wiki/`).
- `src/mcp_servers/web_search_server.py` — MCP-сервер веб-поиска (Anthropic
  web_search tool), используется вместо Gemini-only `google_search`.
- `src/agents/` — ADK-агенты: `orchestrator` (роутинг), `ingestion_agent`
  (скрин → структурированные данные), `wiki_writer_agent` (пишет вики),
  `enrichment_agent` (рейтинги/альтернативы через веб-поиск), `query_agent`
  (отвечает на вопросы), `reminder_agent` (проактивные напоминания про кэшбек).
- `src/skills/` — переиспользуемые узкие возможности поверх агентов
  (movie_summary, cashback_report, expiry_check, course_alternative).
- `src/security/` — allowlist по chat_id и защита от prompt injection в
  данных со скриншотов.
- `src/bot/telegram_bot.py`, `scripts/run_bot.py` — Telegram-интерфейс и точка входа.
