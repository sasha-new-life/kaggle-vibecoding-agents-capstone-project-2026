"""Fixed extraction schema that ingestion_agent must fill in.

This is passed to the LLM as `output_schema` (ADK's structured-output
mechanism), so the model is constrained to emit exactly these fields rather
than free-form JSON. That is itself a security boundary: whatever text is on
a screenshot, the ingestion agent's output is coerced into this shape before
anything downstream (wiki_writer_agent) ever sees it — stray/oversized/
unexpected fields from a malicious screenshot are dropped, not propagated.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ScreenshotType(str, Enum):
    MOVIE = "movie"
    COURSE = "course"
    CASHBACK = "cashback"
    BLOGGER = "blogger"
    GAME = "game"
    OTHER = "other"


class ExtractionResult(BaseModel):
    screenshot_type: ScreenshotType = Field(
        description="What kind of saved content this screenshot shows."
    )
    title: str = Field(
        default="",
        description="Movie/course/blogger/game (puzzle) title or name, if applicable.",
    )
    topic: str = Field(
        default="", description="Course topic, or blogger's content niche."
    )
    genre: str = Field(default="", description="Movie/show genre, if visible.")
    country: str = Field(
        default="", description="Movie/show country of origin, if visible."
    )
    rating: str = Field(
        default="",
        description=(
            "Movie/show rating shown on screen, WITH its source, e.g. "
            "'IMDb 8.5' or 'Кинопоиск 8.3' - never a bare number."
        ),
    )
    year: str = Field(default="", description="Movie/show release year, if visible.")
    duration: str = Field(
        default="", description="Movie/show runtime (e.g. '2ч 46м'), if visible."
    )
    platform: str = Field(
        default="", description="Streaming/course/social platform mentioned, if any."
    )
    source_blogger: str = Field(
        default="",
        description=(
            "If this movie/course was recommended by a blogger/creator's social "
            "post (not a streaming app listing), that account's name - kept "
            "separate from `title` so the blogger can be registered regardless "
            "of screenshot_type."
        ),
    )
    bank: str = Field(default="", description="Bank name, for cashback screenshots.")
    category: str = Field(
        default="", description="Cashback category (e.g. 'Аптеки', 'АЗС')."
    )
    percent: str = Field(default="", description="Cashback percent, as shown.")
    month: str = Field(
        default="",
        description="Cashback month as YYYY-MM if visible on screen, else empty.",
    )
    note: str = Field(
        default="", description="Any other short useful detail worth keeping."
    )
    confidence_note: str = Field(
        default="",
        description="One short sentence on anything ambiguous in the screenshot.",
    )
