"""Rules for a clip's title, description and hashtags.

The picker, web GUI and Discord bot all go through here, so an edit made in
one place is cleaned the same way everywhere.
"""

from __future__ import annotations

import re

MAX_TITLE = 100
MAX_DESCRIPTION = 4000
MAX_HASHTAGS = 15
DEFAULT_HASHTAGS = ["#shorts"]


def clean_title(value) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    # YouTube rejects angle brackets in titles and descriptions
    return text.replace("<", "").replace(">", "")[:MAX_TITLE].strip()


def clean_description(value) -> str:
    text = str(value or "").replace("\r\n", "\n").replace("<", "").replace(">", "")
    return text.strip()[:MAX_DESCRIPTION].strip()


def clean_hashtags(value) -> list[str]:
    """Hashtags from a list, or from text split on spaces and commas."""
    if isinstance(value, str):
        parts = re.split(r"[\s,]+", value)
    elif isinstance(value, (list, tuple)):
        parts = [str(v) for v in value]
    else:
        parts = []
    # "#a#b" is two tags; "game clips" as one list item is one tag
    parts = [piece for part in parts for piece in part.split("#")]
    tags: list[str] = []
    seen: set[str] = set()
    for part in parts:
        word = re.sub(r"[^\w]", "", part)
        if word and word.lower() not in seen:
            seen.add(word.lower())
            tags.append("#" + word)
    return tags[:MAX_HASHTAGS]


def game_tag(game: str) -> str:
    """The hashtag for a game: "Red Dead Redemption 2" → "#reddeadredemption2"."""
    return "".join(clean_hashtags([game.replace("#", "")])).lower()


def with_game(hashtags: list[str] | None, game: str, old: str = "") -> list[str] | None:
    """*hashtags* with *game*'s first, in place of the *old* game's."""
    tag = game_tag(game)
    if not tag and not game_tag(old):
        return hashtags
    tags = DEFAULT_HASHTAGS if hashtags is None else hashtags
    rest = [t for t in tags if t.lower() not in (tag, game_tag(old))]
    return ([tag] if tag else []) + rest[:MAX_HASHTAGS - bool(tag)]


def clean_changes(changes: dict) -> dict:
    """Cleaned values for an edit of some of the three fields.

    Raises:
        ValueError: nothing to change, an unknown field, or an empty title.
    """
    cleaners = {"title": clean_title, "description": clean_description, "hashtags": clean_hashtags}
    unknown = [k for k in changes if k not in cleaners]
    if unknown or not changes:
        raise ValueError(f"Send one or more of: {', '.join(cleaners)}")
    out = {key: cleaners[key](value) for key, value in changes.items()}
    if out.get("title") == "":
        raise ValueError("The title can't be empty")
    return out


def text_fields(clip: dict, video_title: str = "") -> dict:
    """A clip's title, description and hashtags, with defaults for gaps."""
    hashtags = clip.get("hashtags")
    return {
        "title": clip.get("title") or clean_title(video_title) or "Untitled clip",
        "description": clip.get("description") or "",
        "hashtags": list(DEFAULT_HASHTAGS) if hashtags is None else list(hashtags),
    }
