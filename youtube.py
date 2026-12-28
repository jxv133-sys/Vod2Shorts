"""Signing in to YouTube and uploading one video, over Google's plain HTTP API.

Sign-in is the "enter this code at google.com/device" kind, because Google refuses
ordinary web sign-in for a server on a private address. The client id and secret
come from the environment; the tokens Google gives are kept in ``youtube.json`` in
the data folder, readable by this user only. Nothing here logs or returns a token.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time

import requests

DEVICE_URL = "https://oauth2.googleapis.com/device/code"
TOKEN_URL = "https://oauth2.googleapis.com/token"
API_URL = "https://www.googleapis.com/youtube/v3"
UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
SCOPE = "https://www.googleapis.com/auth/youtube"  # upload alone isn't allowed for this sign-in
GAMING = "20"
TIMEOUT = 30
SEND_TIMEOUT = (30, 600)
MAX_TITLE = 100
MAX_DESCRIPTION_BYTES = 5000


class YouTubeError(Exception):
    """This upload was refused, and trying it again as it is won't help."""


class NotConnected(YouTubeError):
    """Nobody is signed in, or Google ended the sign-in."""


class DailyLimit(YouTubeError):
    """YouTube takes no more uploads for now."""


class TryLater(YouTubeError):
    """The network or YouTube had a hiccup; the same upload can carry on."""


def _reason(response: requests.Response) -> tuple[str, str]:
    """``(reason, message)`` from an API error."""
    try:
        error = response.json()["error"]
        reason = (error.get("errors") or [{}])[0].get("reason") or ""
        return reason, re.sub(r"<[^>]+>", "", error.get("message") or "")
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        return "", ""


def _check(response: requests.Response) -> requests.Response:
    """*response* if it went well, else the matching error."""
    if response.status_code < 300:
        return response
    reason, message = _reason(response)
    if reason in ("quotaExceeded", "uploadLimitExceeded", "dailyLimitExceeded"):
        raise DailyLimit("YouTube's daily upload limit is reached")
    if response.status_code == 429 or response.status_code >= 500 or \
            reason in ("rateLimitExceeded", "userRateLimitExceeded"):
        raise TryLater(f"YouTube answered with an error ({response.status_code})")
    if response.status_code == 401:
        if reason == "youtubeSignupRequired":
            raise NotConnected("That Google account has no YouTube channel")
        raise NotConnected("YouTube no longer accepts the sign-in. Connect it again.")
    raise YouTubeError(message or f"YouTube refused it ({response.status_code})")


def video_details(title: str, description: str, hashtags: list[str], privacy: str) -> dict:
    """The body YouTube wants; text that is too long is cut."""
    tags = " ".join(hashtags)
    room = MAX_DESCRIPTION_BYTES - len(tags.encode()) - 2
    text = description.encode()[:max(0, room)].decode(errors="ignore").strip()
    return {
        "snippet": {"title": title[:MAX_TITLE], "categoryId": GAMING,
                    "description": "\n\n".join(part for part in (text, tags) if part)},
        "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False},
    }


class YouTube:
    def __init__(self, state_path: str) -> None:
        self.state_path = state_path
        self._lock = threading.RLock()
        self._access = ("", 0.0)        # token, when it stops working
        self._pending: dict | None = None
        self.problem = ""               # why the last sign-in or refresh failed

    # -- saved state ---------------------------------------------------------

    def _load(self) -> dict:
        try:
            with open(self.state_path, encoding="utf-8") as fh:
                state = json.load(fh)
            return state if isinstance(state, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save(self, state: dict) -> None:
        temporary = self.state_path + ".new"
        with open(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w",
                  encoding="utf-8") as fh:
            json.dump(state, fh)
        os.replace(temporary, self.state_path)

    @staticmethod
    def _client() -> dict:
        return {"client_id": os.environ.get("YOUTUBE_CLIENT_ID", "").strip(),
                "client_secret": os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip()}

    @property
    def set_up(self) -> bool:
        return all(self._client().values())

    @property
    def connected(self) -> bool:
        return self.set_up and bool(self._load().get("refresh_token"))

    def status(self) -> dict:
        """What the web page shows. While a code waits to be entered, this also
        asks Google whether it has been."""
        with self._lock:
            self._poll()
            pending = self._pending
            return {"set_up": self.set_up, "connected": self.connected,
                    "channel": self._load().get("channel", ""), "problem": self.problem,
                    "code": pending["user_code"] if pending else "",
                    "code_url": pending["url"] if pending else ""}

    # -- signing in ----------------------------------------------------------

    @staticmethod
    def _post(url: str, data: dict) -> tuple[int, dict]:
        try:
            response = requests.post(url, data=data, timeout=TIMEOUT)
            body = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise TryLater("Can't reach Google right now") from exc
        return response.status_code, body if isinstance(body, dict) else {}

    def connect(self) -> None:
        """Ask Google for a code to enter; ``status`` then shows it."""
        client = self._client()
        if not self.set_up:
            raise YouTubeError("Set YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET in .env first")
        status, body = self._post(DEVICE_URL, {"client_id": client["client_id"], "scope": SCOPE})
        if status != 200 or not body.get("device_code"):
            if body.get("error") in ("invalid_client", "unauthorized_client"):
                raise YouTubeError("Google doesn't know that client. Its type must be "
                                   "“TVs and Limited Input devices”.")
            raise YouTubeError(f"Google said no: {body.get('error_description') or body.get('error') or status}")
        with self._lock:
            now = time.time()
            self.problem = ""
            self._pending = {"device_code": body["device_code"], "user_code": body["user_code"],
                             "url": body.get("verification_url") or "https://www.google.com/device",
                             "until": now + float(body.get("expires_in") or 1800),
                             "wait": float(body.get("interval") or 5), "next": 0.0}
            self._pending["next"] = now + self._pending["wait"]

    def _poll(self) -> None:
        pending, now = self._pending, time.time()
        if pending is None or now < pending["next"]:
            return
        if now > pending["until"]:
            self._pending, self.problem = None, "The code ran out. Get a new one."
            return
        pending["next"] = now + pending["wait"]
        try:
            _status, body = self._post(TOKEN_URL, {
                **self._client(), "device_code": pending["device_code"],
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code"})
        except TryLater:
            return
        error = body.get("error")
        if error == "slow_down":
            pending["wait"] += 5
        elif error and error != "authorization_pending":
            self._pending = None
            self.problem = "Access wasn't allowed." if error == "access_denied" \
                else f"Google said no: {body.get('error_description') or error}"
        elif body.get("refresh_token"):
            self._pending, self.problem = None, ""
            self._access = (body["access_token"], now + float(body.get("expires_in") or 3600) - 60)
            state = {"refresh_token": body["refresh_token"], "channel": ""}
            self._save(state)
            try:
                found = self._call("GET", f"{API_URL}/channels",
                                   params={"part": "snippet", "mine": "true"}).json()
                state["channel"] = found["items"][0]["snippet"]["title"]
                self._save(state)
            except (YouTubeError, ValueError, KeyError, IndexError, TypeError):
                pass  # only a name to show

    def disconnect(self) -> None:
        with self._lock:
            self._pending, self._access, self.problem = None, ("", 0.0), ""
            if os.path.exists(self.state_path):
                os.remove(self.state_path)

    def _token(self, renew: bool = False) -> str:
        with self._lock:
            token, until = self._access
            if token and not renew and time.time() < until:
                return token
            refresh = self._load().get("refresh_token")
            if not refresh or not self.set_up:
                raise NotConnected("YouTube isn't connected")
            status, body = self._post(TOKEN_URL, {**self._client(), "refresh_token": refresh,
                                                  "grant_type": "refresh_token"})
            if status >= 500 or status == 429:
                raise TryLater("Google had a hiccup while renewing the sign-in")
            if not body.get("access_token"):
                if body.get("error") != "invalid_grant":  # our own set-up is wrong; stay signed in
                    raise NotConnected("Google refused the client. Check YOUTUBE_CLIENT_ID and "
                                       "YOUTUBE_CLIENT_SECRET in .env.")
                self.disconnect()
                self.problem = ("Google ended the sign-in. Connect again. If this happens every "
                                "week, set the Google app to “In production”.")
                raise NotConnected(self.problem)
            self._access = (body["access_token"], time.time() + float(body.get("expires_in") or 3600) - 60)
            return body["access_token"]

    def _call(self, method: str, url: str, headers: dict | None = None, **kw) -> requests.Response:
        """A request as the signed-in channel; a stale token is renewed once."""
        for renew in (False, True):
            auth = {"Authorization": f"Bearer {self._token(renew)}", **(headers or {})}
            try:
                response = requests.request(method, url, headers=auth, timeout=TIMEOUT, **kw)
            except requests.RequestException as exc:
                raise TryLater("Can't reach YouTube right now") from exc
            if response.status_code != 401:
                break
        return _check(response)

    # -- uploading -----------------------------------------------------------

    def start_upload(self, details: dict, size: int) -> str:
        """Announce a video; returns the address to send it to, good for days."""
        response = self._call(
            "POST", UPLOAD_URL, params={"uploadType": "resumable", "part": "snippet,status"},
            json=details, headers={"X-Upload-Content-Length": str(size),
                                   "X-Upload-Content-Type": "video/mp4"})
        session = response.headers.get("Location", "")
        if not session:
            raise TryLater("YouTube didn't say where to send the video")
        return session

    def send(self, session: str, path: str, resumed: bool = False) -> dict:
        """Send the file, or what YouTube still misses of it; returns the video.

        With *resumed* YouTube is asked first what it has, so a video that did get
        there before the connection broke isn't posted twice.
        """
        size = os.path.getsize(path)
        have = 0
        try:
            if resumed:
                response = requests.put(session, timeout=TIMEOUT, allow_redirects=False, headers={
                    "Content-Length": "0", "Content-Range": f"bytes */{size}"})
                if response.status_code in (404, 410):
                    raise YouTubeError("YouTube lost track of this upload. Check that it isn't on "
                                       "your channel already before you try again.")
                if response.status_code != 308:
                    return self._video(response)
                got = re.fullmatch(r"bytes=0-(\d+)", response.headers.get("Range", ""))
                have = int(got[1]) + 1 if got else 0
            with open(path, "rb") as fh:
                fh.seek(have)
                headers = {"Content-Type": "video/mp4"}
                if have:
                    headers["Content-Range"] = f"bytes {have}-{size - 1}/{size}"
                response = requests.put(session, data=fh, headers=headers, timeout=SEND_TIMEOUT,
                                        allow_redirects=False)
        except requests.RequestException as exc:
            raise TryLater("The connection to YouTube broke") from exc
        if response.status_code == 308:
            raise TryLater("YouTube got only part of the video")
        return self._video(response)

    @staticmethod
    def _video(response: requests.Response) -> dict:
        try:
            video = _check(response).json()
            return {"id": video["id"], "privacy": (video.get("status") or {}).get("privacyStatus", "")}
        except (ValueError, KeyError, TypeError) as exc:
            raise TryLater("YouTube's answer made no sense") from exc
