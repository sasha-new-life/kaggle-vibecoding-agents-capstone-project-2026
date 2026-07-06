"""Agent skill: deterministic chat-formatting for movie list replies.

Why this exists: query_agent used to be told (in prose) to hand-format every
movie list with the right genre icon, country flag, numbering, and bold
title on every single reply. LLMs - especially smaller/cheaper ones - drift
on this over time and fall back to plain prose or drop the icons/flags. The
actual rendering (icon/flag lookup, numbering, bullet layout) has zero
ambiguity once the underlying fields are known, so it belongs in code, not
in a prompt the model has to re-derive from memory every turn. The agent's
job is reduced to gathering the fields (from the wiki + web_search, see
query_agent rule 4) and calling render_movie_list - then relaying its output
verbatim.
"""

from __future__ import annotations

import re

# Order matters: first substring match wins, so more specific genres
# (e.g. "sci-fi") must come before generic ones they could overlap with.
_GENRE_ICONS: list[tuple[str, str]] = [
    ("romance", "💕"),
    ("romantic", "💕"),
    ("detective", "🔍"),
    ("crime", "🔍"),
    ("mystery", "🔍"),
    ("drama", "🎭"),
    ("comedy", "😂"),
    ("sci-fi", "🚀"),
    ("science fiction", "🚀"),
    ("фантастика", "🚀"),
    ("thriller", "😱"),
    ("horror", "😱"),
    ("ужас", "😱"),
    ("action", "💥"),
    ("боевик", "💥"),
    ("fantasy", "🧙"),
    ("adventure", "🗺️"),
    ("приключен", "🗺️"),
    ("animation", "🎨"),
    ("animated", "🎨"),
    ("мультфильм", "🎨"),
    ("documentary", "🎥"),
    ("документал", "🎥"),
    ("musical", "🎵"),
    ("мюзикл", "🎵"),
]
_GENRE_ICON_UNKNOWN = "🎞️"
_GENRE_ICON_OTHER = "🌍"

# Common English/Russian country names/aliases -> ISO 3166-1 alpha-2. Not
# exhaustive - _country_flag() falls back gracefully for anything missing.
_COUNTRY_CODES: dict[str, str] = {
    "usa": "US", "us": "US", "united states": "US", "united states of america": "US",
    "сша": "US",
    "uk": "GB", "united kingdom": "GB", "great britain": "GB", "britain": "GB",
    "england": "GB", "великобритания": "GB", "англия": "GB",
    "france": "FR", "франция": "FR",
    "germany": "DE", "германия": "DE",
    "russia": "RU", "россия": "RU",
    "japan": "JP", "япония": "JP",
    "south korea": "KR", "korea": "KR", "южная корея": "KR", "корея": "KR",
    "italy": "IT", "италия": "IT",
    "spain": "ES", "испания": "ES",
    "canada": "CA", "канада": "CA",
    "australia": "AU", "австралия": "AU",
    "ukraine": "UA", "украина": "UA",
    "china": "CN", "китай": "CN",
    "india": "IN", "индия": "IN",
    "brazil": "BR", "бразилия": "BR",
    "mexico": "MX", "мексика": "MX",
    "sweden": "SE", "швеция": "SE",
    "norway": "NO", "норвегия": "NO",
    "denmark": "DK", "дания": "DK",
    "finland": "FI", "финляндия": "FI",
    "netherlands": "NL", "holland": "NL", "нидерланды": "NL",
    "belgium": "BE", "бельгия": "BE",
    "poland": "PL", "польша": "PL",
    "ireland": "IE", "ирландия": "IE",
    "austria": "AT", "австрия": "AT",
    "switzerland": "CH", "швейцария": "CH",
    "portugal": "PT", "португалия": "PT",
    "greece": "GR", "греция": "GR",
    "turkey": "TR", "турция": "TR",
    "israel": "IL", "израиль": "IL",
    "iran": "IR", "иран": "IR",
    "thailand": "TH", "таиланд": "TH",
    "hong kong": "HK", "гонконг": "HK",
    "taiwan": "TW", "тайвань": "TW",
    "new zealand": "NZ", "новая зеландия": "NZ",
    "argentina": "AR", "аргентина": "AR",
    "czech republic": "CZ", "czechia": "CZ", "чехия": "CZ",
    "hungary": "HU", "венгрия": "HU",
    "romania": "RO", "румыния": "RO",
    "iceland": "IS", "исландия": "IS",
}


def _flag_from_code(code: str) -> str:
    code = code.strip().upper()
    if len(code) != 2 or not code.isalpha():
        return ""
    return "".join(chr(0x1F1E6 + ord(ch) - ord("A")) for ch in code)


def country_flag(country: str) -> str:
    """Best-effort country name -> flag emoji(s). Handles multi-country
    strings like "Japan/Germany" -> two flags. Falls back to a generic globe
    (never raises, never blocks a reply just because a country is exotic)."""
    country = (country or "").strip()
    if not country:
        return ""
    parts = [p.strip() for p in re.split(r"[/,&]| and ", country) if p.strip()]
    flags = []
    for part in parts:
        code = _COUNTRY_CODES.get(part.lower())
        flag = _flag_from_code(code) if code else ""
        flags.append(flag or "🌐")
    return "".join(flags) if flags else "🌐"


def genre_icon(genre: str) -> str:
    """Best-effort genre -> icon. Empty genre = unknown icon, non-empty but
    unrecognized genre = generic "other" icon (never raises). When multiple
    genre keywords are present (e.g. "Horror / supernatural mystery"), the
    EARLIEST one in the string wins, since genre strings conventionally list
    the primary genre first."""
    genre = (genre or "").strip()
    if not genre:
        return _GENRE_ICON_UNKNOWN
    lowered = genre.lower()
    best_pos, best_icon = None, None
    for keyword, icon in _GENRE_ICONS:
        pos = lowered.find(keyword)
        if pos != -1 and (best_pos is None or pos < best_pos):
            best_pos, best_icon = pos, icon
    return best_icon or _GENRE_ICON_OTHER


def format_movie_entry(
    number: int,
    title: str,
    country: str = "",
    year: str = "",
    genre: str = "",
    rating: str = "",
    rating_source: str = "",
    description: str = "",
) -> str:
    """Renders exactly ONE movie as a numbered block with the mandatory
    genre icon + bold title line, followed by up to three unnumbered
    sub-bullets (country/flag+year, genre+rating, description) - any field
    left blank is silently omitted as its own sub-bullet, never shown as
    "Unknown". This is the single source of truth for the movie chat
    template; prefer render_movie_list for more than one movie so the
    numbering stays correct.
    """
    icon = genre_icon(genre)
    lines = [f"{number}. {icon} **{title.strip()}**"]

    if country or year:
        flag = country_flag(country)
        bit = " ".join(x for x in [flag, country.strip()] if x)
        if year:
            bit = f"{bit}, {year}" if bit else str(year)
        lines.append(f"   - {bit}")

    if genre or rating:
        rating_bit = ""
        if rating:
            rating_num = None
            try:
                rating_num = float(str(rating).replace(",", "."))
            except ValueError:
                pass
            shown_rating = f"**{rating}**" if (rating_num or 0) >= 7.0 else str(rating)
            rating_bit = f"{rating_source} {shown_rating}".strip() if rating_source else shown_rating
        bit = ", ".join(x for x in [genre.strip(), rating_bit] if x)
        if bit:
            lines.append(f"   - {bit}")

    if description:
        lines.append(f"   - {description.strip()}")

    return "\n".join(lines)


def render_movie_list(movies: list[dict], start_index: int = 1, detailed: bool = True) -> str:
    """Renders a full numbered movie list block ready to paste into the chat
    reply VERBATIM (do not re-format, re-order, re-bold, or add/remove
    emojis on top of this output - just relay it as-is, optionally preceded
    by an un-numbered section heading of your own).

    Args:
      movies: list of dicts, one per movie, each with keys:
        title (required - canonical original release title, already resolved,
        e.g. "The Gift" or "La Belle Verte (The Beautiful Green)"),
        country, year, genre, rating, rating_source, description (all optional
        strings - omit a key or leave it "" if that piece of info is unknown,
        it will simply not be shown rather than printed as "Unknown";
        ignored entirely when detailed=False).
      start_index: the number the first movie in this call should get - use
        this to keep numbering continuous across multiple grouped sections
        (e.g. pass 3 for a "watched" section shown after a 2-item
        "want to watch" section).
      detailed: True (default) = full template with genre icon, flag,
        rating, description sub-bullets (see format_movie_entry). False =
        compact "N. **Title**" lines only, one per movie, no icon/flag/
        sub-bullets - use this when the user wants just a plain title list
        (e.g. watched movies on the default Films summary, where
        want-to-watch stays detailed but watched is title-only).

    Returns the joined output (blocks separated by a blank line when
    detailed, one line per movie when not), or an empty string if `movies`
    is empty.
    """
    if not movies:
        return ""
    if not detailed:
        lines = [
            f"{start_index + offset}. **{movie.get('title', '').strip()}**"
            for offset, movie in enumerate(movies)
            if isinstance(movie, dict) and movie.get("title")
        ]
        return "\n".join(lines)
    blocks = []
    for offset, movie in enumerate(movies):
        if not isinstance(movie, dict) or not movie.get("title"):
            continue
        blocks.append(
            format_movie_entry(
                number=start_index + offset,
                title=movie.get("title", ""),
                country=movie.get("country", ""),
                year=str(movie.get("year", "") or ""),
                genre=movie.get("genre", ""),
                rating=str(movie.get("rating", "") or ""),
                rating_source=movie.get("rating_source", ""),
                description=movie.get("description", ""),
            )
        )
    return "\n\n".join(blocks)
