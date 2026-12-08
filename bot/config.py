"""Bot settings, read from environment variables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

DEFAULT_API_URL = "http://app:6800"


@dataclass(frozen=True)
class BotConfig:
    token: str
    guild_id: int
    api_url: str
    api_token: str
    channel_id: int | None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "BotConfig":
        """Raises ValueError naming every missing or malformed variable."""
        problems = [name for name in ("DISCORD_TOKEN", "DISCORD_GUILD_ID", "VOD2SHORTS_API_TOKEN")
                    if not (env.get(name) or "").strip()]
        if problems:
            raise ValueError("Missing environment variables: " + ", ".join(problems))

        def snowflake(name: str) -> int | None:
            raw = (env.get(name) or "").strip()
            if not raw:
                return None
            if not raw.isdigit():
                raise ValueError(f"{name} must be a numeric Discord ID (got {raw!r})")
            return int(raw)

        return cls(
            token=env["DISCORD_TOKEN"].strip(),
            guild_id=snowflake("DISCORD_GUILD_ID"),
            api_url=(env.get("VOD2SHORTS_API_URL") or DEFAULT_API_URL).strip().rstrip("/"),
            api_token=env["VOD2SHORTS_API_TOKEN"].strip(),
            channel_id=snowflake("DISCORD_CHANNEL_ID"),
        )
