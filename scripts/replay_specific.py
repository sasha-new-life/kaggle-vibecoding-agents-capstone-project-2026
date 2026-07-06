"""One-off recovery script: replays a specific, explicit list of raw/
screenshot ids through the real ingest pipeline. Unlike
replay_raw_recovery.py (which walks the entire raw/ directory), this only
touches the ids passed on the command line - use it to file the last few
known-missing screenshots without re-touching pages that are already correct.

Usage:
  .venv/bin/python scripts/replay_specific.py <source_id> [<source_id> ...]
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.replay_raw_recovery import (  # noqa: E402
    DEFAULT_CAPTION,
    RAW_DIR,
    classify,
    ingest,
    _today_from_source_id,
)
from src.llm_config import require_llm_api_key  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("replay_specific")


async def main(source_ids: list[str]) -> None:
    require_llm_api_key()
    for source_id in source_ids:
        folder = RAW_DIR / source_id
        image_path = folder / "original.jpg"
        if not image_path.exists():
            logger.warning("%s: no original.jpg, skipping", source_id)
            continue

        today = _today_from_source_id(source_id)
        image_bytes = image_path.read_bytes()

        extraction = await classify(image_bytes, DEFAULT_CAPTION, today)
        logger.info("%s: classified as %s", source_id, extraction)

        result = await ingest(image_bytes, DEFAULT_CAPTION, today, source_id)
        logger.info("%s: ingest result -> %s", source_id, result)


if __name__ == "__main__":
    ids = sys.argv[1:]
    if not ids:
        print(__doc__)
        sys.exit(1)
    asyncio.run(main(ids))
