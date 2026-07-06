# saved-wiki-agent

A Telegram bot that turns a stream of screenshots (movies/courses/bloggers/cashback)
you save for yourself into a living markdown wiki — following Andrej Karpathy's
["LLM wiki"](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f)
concept: not embeddings and vector search, but an agent that reads the source
itself, extracts the data, and **integrates** it into existing wiki pages
(`wiki/`), maintaining a catalog (`wiki/index.md`) and a change log
(`wiki/log.md`).

Built for the Kaggle "AI Agents: Intensive Vibe Coding Capstone".
See `SUBMISSION.md` for the course concepts demonstrated.

## Quick start

```bash
uv sync
cp .env.example .env   # fill in API key, TELEGRAM_BOT_TOKEN, OWNER_CHAT_ID
uv run python scripts/run_bot.py
```

Agents run through ADK's `LiteLlm` (not Gemini). Default model is Claude Haiku 4.5
(`ANTHROPIC_API_KEY`). For an OpenAI-compatible API, set `LLM_PROVIDER=openai`,
`OPENAI_API_KEY`, and optionally `LLM_API_BASE` (custom endpoint).
Telegram reply language: `BOT_RESPONSE_LANGUAGE=ru` (default) or `en`.
The wiki and its content always stay in their original language.

After that, just write to / forward screenshots and questions to the bot on Telegram.

## Structure

- `wiki/` — the wiki itself: only `SCHEMA.md` (maintenance rules) ships in the
  repo — `index.md` (catalog), `log.md` (change log), and the category pages
  (`movies/`, `courses/`, `bloggers/`, `cashback/`, `games/`) are the user's
  personal data, so they're not in git and get created automatically the
  first time the bot is used.
- `raw/` — immutable source screenshots and the JSON extracted from them (not in git).
- `src/mcp_servers/wiki_server.py` — MCP server, the single access point to
  the wiki (sandboxed to the `wiki/` directory).
- `src/mcp_servers/web_search_server.py` — web search MCP server (Anthropic's
  web_search tool), used instead of the Gemini-only `google_search`.
- `src/agents/` — ADK agents: `orchestrator` (routing), `ingestion_agent`
  (screenshot → structured data), `wiki_writer_agent` (writes to the wiki),
  `enrichment_agent` (ratings/alternatives via web search), `query_agent`
  (answers questions), `reminder_agent` (proactive cashback reminders).
- `src/skills/` — narrow, reusable capabilities layered on top of the agents
  (`movie_summary`/`movie_format`/`movies_by_actor`, `cashback_report`,
  `games_progress`, `expiry_check`, `course_alternative`).
- `src/security/` — chat_id allowlist and prompt-injection protection for
  data extracted from screenshots.
- `src/bot/telegram_bot.py`, `scripts/run_bot.py` — Telegram interface and entry point.
