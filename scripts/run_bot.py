import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

load_dotenv()
logging.basicConfig(level=logging.INFO)

from src.bot.telegram_bot import Bot  # noqa: E402
from src.llm_config import require_llm_api_key  # noqa: E402


def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set (check your .env)")
    require_llm_api_key()
    if not os.environ.get("OWNER_CHAT_ID", "").strip():
        raise RuntimeError("OWNER_CHAT_ID is not set (check your .env)")

    bot = Bot(telegram_token=token)
    bot.run()


if __name__ == "__main__":
    main()
