"""Server-wide settings that the Discord bot can view and change.

Values arrive as text from Discord (``"8"``, ``"yes"``) or as JSON values
from the API; ``validate_setting`` turns either into the stored type and
explains what's wrong in words a Discord user can act on.
"""

from __future__ import annotations

import re
from typing import Any

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large"]
DOWNLOAD_QUALITIES = [360, 480, 720, 1080]
EDIT_STYLES = ["off", "clean", "hype"]

DEFAULT_SETTINGS: dict[str, Any] = {
    "top_n": 5,
    "whisper_model": "base",
    "language": "auto",
    "llm_enabled": False,
    "llm_model": "llama3.2:1b",
    "download_quality": 720,
    "edit_style": "clean",
    "idle_hands": False,
    "whisper_on_pc": False,
    "cache_days": 10,
}

# Choices the bot offers for each key (None = free text)
SETTING_CHOICES: dict[str, list[str] | None] = {
    "top_n": None,
    "whisper_model": WHISPER_MODELS,
    "language": None,
    "llm_enabled": ["true", "false"],
    "llm_model": None,
    "download_quality": [str(q) for q in DOWNLOAD_QUALITIES],
    "edit_style": EDIT_STYLES,
    "idle_hands": ["true", "false"],
    "whisper_on_pc": ["true", "false"],
    "cache_days": None,
}

SETTING_DESCRIPTIONS: dict[str, str] = {
    "top_n": "Clips per VOD (1–20)",
    "whisper_model": "Transcription model (bigger = slower, more accurate)",
    "language": "Spoken language: auto, or a 2-letter code like en",
    "llm_enabled": "Score clips with the Ollama server at OLLAMA_HOST",
    "llm_model": "Ollama model name (must be pulled on that server)",
    "download_quality": "Max download resolution",
    "edit_style": "Editing: off (captions only), clean (cuts, cold opens, zooms) or hype (adds shake and boom)",
    "idle_hands": "Take turns for the PC's GPU with Idle Hands at IDLE_HANDS_ADDRESS",
    "whisper_on_pc": "Transcribe on the PC's graphics card, through Idle Hands (turns idle_hands on too)",
    "cache_days": "Days to keep downloaded VODs and unreviewed clips (1–60)",
}

_TRUE = {"true", "yes", "on", "1", "y"}
_FALSE = {"false", "no", "off", "0", "n"}


def _int_in_range(key: str, raw: Any, low: int, high: int) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{key} must be a whole number from {low} to {high}")
    try:
        value = int(str(raw).strip())
    except ValueError:
        raise ValueError(f"{key} must be a whole number from {low} to {high}") from None
    if not low <= value <= high:
        raise ValueError(f"{key} must be from {low} to {high} (got {value})")
    return value


def _bool(key: str, raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f"{key} must be true or false")


def validate_setting(key: str, raw: Any) -> Any:
    """Return ``raw`` converted to the setting's type.

    Raises:
        ValueError: unknown key, or a value outside the allowed range.
    """
    if key not in DEFAULT_SETTINGS:
        raise ValueError(f"Unknown setting '{key}'. Settings: {', '.join(DEFAULT_SETTINGS)}")

    if key == "top_n":
        return _int_in_range(key, raw, 1, 20)
    if key == "cache_days":
        return _int_in_range(key, raw, 1, 60)
    if key == "download_quality":
        value = _int_in_range(key, raw, min(DOWNLOAD_QUALITIES), max(DOWNLOAD_QUALITIES))
        if value not in DOWNLOAD_QUALITIES:
            raise ValueError(f"download_quality must be one of {', '.join(map(str, DOWNLOAD_QUALITIES))}")
        return value
    if key in ("llm_enabled", "idle_hands", "whisper_on_pc"):
        return _bool(key, raw)
    if key == "whisper_model":
        value = str(raw).strip().lower()
        if value not in WHISPER_MODELS:
            raise ValueError(f"whisper_model must be one of {', '.join(WHISPER_MODELS)}")
        return value
    if key == "edit_style":
        value = str(raw).strip().lower()
        if value not in EDIT_STYLES:
            raise ValueError(f"edit_style must be one of {', '.join(EDIT_STYLES)}")
        return value
    if key == "language":
        value = str(raw).strip().lower()
        if value != "auto" and not re.fullmatch(r"[a-z]{2}", value):
            raise ValueError("language must be auto or a 2-letter code like en")
        return value
    # llm_model
    value = str(raw).strip()
    if not value:
        raise ValueError("llm_model can't be empty")
    return value
