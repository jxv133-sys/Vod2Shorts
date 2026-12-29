"""Async client for the web server's /api/bot endpoints."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import aiohttp

DEFAULT_TIMEOUT = aiohttp.ClientTimeout(total=60)
# Encoding a preview can take a few minutes for a long clip
PREVIEW_TIMEOUT = aiohttp.ClientTimeout(total=900)
CHANNEL_TIMEOUT = aiohttp.ClientTimeout(total=300)     # a long list is read page by page


class ApiError(Exception):
    """The server said no (``status`` is the HTTP code) or couldn't be reached (0)."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"{status}: {message}")
        self.status = status
        self.message = message


class ApiClient:
    def __init__(self, base_url: str, token: str, session: aiohttp.ClientSession) -> None:
        self.base_url = base_url.rstrip("/") + "/api/bot"
        self._headers = {"Authorization": f"Bearer {token}"}
        self._session = session

    async def _call(self, method: str, path: str, *, json: Any = None,
                    params: dict | None = None, allow: tuple[int, ...] = (),
                    timeout: aiohttp.ClientTimeout = DEFAULT_TIMEOUT,
                    raw: bool = False) -> tuple[int, Any]:
        """Send a request; return ``(status, body)``.

        Statuses in *allow* come back as-is (body None); other errors raise ApiError.
        """
        try:
            async with self._session.request(method, self.base_url + path, json=json,
                                             params=params, headers=self._headers,
                                             timeout=timeout) as resp:
                if resp.status in allow:
                    return resp.status, None
                if resp.status >= 400:
                    try:
                        message = (await resp.json(content_type=None)).get("error")
                    except Exception:  # noqa: BLE001 — not JSON
                        message = None
                    raise ApiError(resp.status, message or resp.reason or "Request failed")
                body = await resp.read() if raw else await resp.json(content_type=None)
                return resp.status, body
        except ApiError:
            raise
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise ApiError(0, f"Can't reach the Vod2Shorts server: {exc or type(exc).__name__}") \
                from exc

    # -- jobs ------------------------------------------------------------------

    async def create_job(self, url: str, channel_id: str, overrides: dict,
                         cached: str | None = None) -> str:
        """Start a job from *url*, or from an already-downloaded VOD's cache key."""
        payload = {"url": url, "channel_id": str(channel_id), "overrides": overrides}
        if cached:
            payload["cached"] = cached
        _, body = await self._call("POST", "/jobs", json=payload)
        return body["job_id"]

    async def get_job(self, job_id: str) -> dict:
        return (await self._call("GET", f"/jobs/{job_id}"))[1]

    async def following(self) -> list[dict]:
        return (await self._call("GET", "/jobs", params={"following": "1"}))[1]["jobs"]

    async def set_job_discord(self, job_id: str, channel_id: str, status_message_id: str) -> None:
        await self._call("PUT", f"/jobs/{job_id}/discord", json={
            "channel_id": str(channel_id), "status_message_id": str(status_message_id)})

    async def mark_posted(self, job_id: str) -> None:
        await self._call("POST", f"/jobs/{job_id}/posted")

    async def cancel(self, job_id: str) -> None:
        await self._call("POST", f"/jobs/{job_id}/cancel")

    async def queue(self) -> list[dict]:
        body = (await self._call("GET", "/queue"))[1]
        return list(body.get("running", [])) + list(body.get("queued", []))

    # -- clips -----------------------------------------------------------------

    async def preview(self, clip_id: str, max_bytes: int) -> bytes | None:
        """The preview video, or None when the clip can't fit under *max_bytes*."""
        status, body = await self._call("GET", f"/clips/{clip_id}/preview",
                                        params={"max_bytes": str(int(max_bytes))},
                                        allow=(413,), timeout=PREVIEW_TIMEOUT, raw=True)
        return None if status == 413 else body

    async def review(self, clip_id: str, review: str, button: bool = False) -> dict:
        """*button*: it didn't come from a reaction, so old reactions don't undo it."""
        return (await self._call("POST", f"/clips/{clip_id}/review", json={"review": review, "button": button}))[1]

    async def set_clip_message(self, clip_id: str, message_id: str) -> None:
        await self._call("PUT", f"/clips/{clip_id}/discord-message",
                         json={"message_id": str(message_id)})

    async def posted_clips(self) -> list[dict]:
        """``[{clip_id, job_id, message_id, channel_id, review}]`` for posted clips."""
        return (await self._call("GET", "/clips", params={"posted": "1"}))[1]["clips"]

    async def all_clips(self) -> list[dict]:
        return (await self._call("GET", "/clips/all"))[1]["clips"]

    async def get_clip(self, clip_id: str) -> dict:
        return (await self._call("GET", f"/clips/{quote(clip_id, safe='')}"))[1]

    async def edit_clip(self, clip_id: str, changes: dict) -> dict:
        return (await self._call("PATCH", f"/clips/{quote(clip_id, safe='')}", json=changes))[1]

    async def changed_clips(self) -> list[dict]:
        """Posted clips whose Discord message no longer matches the clip."""
        return (await self._call("GET", "/clips/changed"))[1]["clips"]

    async def mark_synced(self, clip_id: str, sync: str) -> None:
        await self._call("POST", f"/clips/{clip_id}/synced", json={"sync": sync})

    async def clip_for_message(self, message_id: str) -> dict | None:
        status, body = await self._call("GET", f"/messages/{message_id}", allow=(404,))
        return None if status == 404 else body

    async def set_game(self, clip_id: str, game: str) -> dict:
        """Set the game of a clip's VOD: ``{game, tag, video_title}``."""
        return (await self._call("POST", f"/clips/{quote(clip_id, safe='')}/game", json={"game": game}))[1]

    # -- YouTube ---------------------------------------------------------------

    async def upload(self, clip_id: str) -> dict:
        """Put a clip in the YouTube upload queue."""
        return (await self._call("POST", f"/clips/{quote(clip_id, safe='')}/upload"))[1]

    async def cancel_upload(self, clip_id: str) -> dict:
        return (await self._call("DELETE", f"/clips/{quote(clip_id, safe='')}/upload"))[1]

    async def uploads(self) -> dict:
        return (await self._call("GET", "/uploads"))[1]

    # -- settings and cache ------------------------------------------------------

    async def get_settings(self) -> dict:
        return (await self._call("GET", "/settings"))[1]

    async def update_settings(self, changes: dict) -> dict:
        return (await self._call("PATCH", "/settings", json=changes))[1]

    async def channel(self) -> dict:
        """The channel that's clipped by itself."""
        return (await self._call("GET", "/channel"))[1]

    async def set_channel(self, url: str, months: float, discord_channel_id: str) -> dict:
        return (await self._call("PUT", "/channel", json={
            "url": url, "months": months, "discord_channel_id": discord_channel_id},
            timeout=CHANNEL_TIMEOUT))[1]

    async def channel_again(self, delete_old: bool) -> dict:
        return (await self._call("POST", "/channel/again", json={"delete_old": delete_old}))[1]

    async def pause_channel(self, now: bool) -> dict:
        return (await self._call("POST", "/channel/pause", json={"now": now}))[1]

    async def resume_channel(self) -> dict:
        return (await self._call("POST", "/channel/resume", json={}))[1]

    async def channel_queue(self) -> dict:
        return (await self._call("GET", "/channel/queue"))[1]

    async def move_in_channel(self, video_id: str, action: str) -> dict:
        return (await self._call("POST", f"/channel/queue/{quote(video_id, safe='')}", json={"action": action}))[1]

    async def stop_channel(self) -> dict:
        return (await self._call("DELETE", "/channel"))[1]

    async def cache(self) -> dict:
        return (await self._call("GET", "/cache"))[1]
