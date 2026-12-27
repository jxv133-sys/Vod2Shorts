"""Ready folders: a kept clip's Short plus the text to paste when uploading it."""

from __future__ import annotations

import os
import re
import tempfile
import zipfile
from typing import IO, Iterable

MAX_FOLDER_NAME = 80
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul",
                     *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


def folder_name(title: str) -> str:
    """*title* as a folder name that works on Windows, macOS and Linux."""
    name = re.sub(r'[\\/:*?"<>|\x00-\x1f\x7f]', "", title)
    name = re.sub(r"\s+", " ", name)[:MAX_FOLDER_NAME].strip(" .")
    if not name:
        return "clip"
    if name.split(".")[0].strip().lower() in _WINDOWS_RESERVED:
        return "_" + name
    return name


def unique_names(titles: Iterable[str]) -> list[str]:
    """Folder names in order; repeats (ignoring case) get " (2)", " (3)"…"""
    used: set[str] = set()
    out = []
    for title in titles:
        base = name = folder_name(title)
        n = 2
        while name.lower() in used:
            name = f"{base} ({n})"
            n += 1
        used.add(name.lower())
        out.append(name)
    return out


def upload_text(fields: dict) -> str:
    """The contents of upload.txt, laid out for copy and paste."""
    body = [part for part in (fields["description"], " ".join(fields["hashtags"])) if part]
    return f"TITLE\n{fields['title']}\n\nDESCRIPTION\n" + "\n\n".join(body) + "\n"


def zip_files(files: Iterable[tuple[str, str]], texts: Iterable[tuple[str, str]] = ()) -> IO[bytes]:
    """A zip of ``(path, name in the zip)`` files and ``(name, text)`` texts.

    It is an open temporary file, gone once closed: videos can be too big to
    hold in memory. Nothing is compressed, since MP4 already is.
    """
    out = tempfile.TemporaryFile(prefix="vod2shorts_zip_")
    try:
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
            for path, name in files:
                archive.write(path, name)
            for name, text in texts:
                archive.writestr(name, text.encode("utf-8"))
        out.seek(0)
    except BaseException:
        out.close()
        raise
    return out


def ready_zip(clips: list[tuple[dict, str]]) -> IO[bytes]:
    """A folder per clip from ``(text fields, path of the Short)`` pairs."""
    names = unique_names(fields["title"] for fields, _path in clips)
    return zip_files(
        [(path, f"{name}/short.mp4") for name, (_f, path) in zip(names, clips)],
        [(f"{name}/upload.txt", upload_text(fields)) for name, (fields, _p) in zip(names, clips)])
