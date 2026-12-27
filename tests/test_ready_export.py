"""Ready folders: names, upload.txt and zips."""

import zipfile

import pytest

from clip_text import clean_changes, clean_hashtags, text_fields
from ready_export import folder_name, ready_zip, unique_names, upload_text


@pytest.mark.parametrize("title,expected", [
    ('What?! "1v4": a/b\\c <3 | *', "What! 1v4 abc 3"), ("  ends with dots... ", "ends with dots"),
    ("???", "clip"), ("", "clip"), ("CON", "_CON"), ("nul.txt", "_nul.txt"), ("..", "clip"),
    ("Ünïcode 🎮 ok", "Ünïcode 🎮 ok"), ("a\nb\tc", "abc"),
])
def test_folder_names_work_on_windows(title, expected):
    assert folder_name(title) == expected


def test_long_names_and_repeats():
    assert len(folder_name("x" * 300)) == 80
    assert unique_names(["Win", "win", "Win (2)", "WIN"]) == ["Win", "win (2)", "Win (2) (2)", "WIN (3)"]


def test_upload_text_layout():
    assert upload_text({"title": "T", "description": "Line", "hashtags": ["#a", "#b"]}) == \
        "TITLE\nT\n\nDESCRIPTION\nLine\n\n#a #b\n"
    assert upload_text({"title": "T", "description": "", "hashtags": []}) == "TITLE\nT\n\nDESCRIPTION\n\n"


def test_zip_has_a_folder_per_clip(tmp_path):
    clips = []
    for i in range(2):
        path = tmp_path / f"{i}.mp4"
        path.write_bytes(bytes([i]) * 10)
        clips.append((text_fields({"title": "Same"}), str(path)))
    with ready_zip(clips) as fh, zipfile.ZipFile(fh) as z:
        assert sorted(z.namelist()) == ["Same (2)/short.mp4", "Same (2)/upload.txt",
                                        "Same/short.mp4", "Same/upload.txt"]
        assert z.read("Same (2)/short.mp4") == b"\x01" * 10
        assert "#shorts" in z.read("Same/upload.txt").decode()


def test_text_rules():
    assert clean_hashtags("#One, two #one  thr-ee #a#b") == ["#One", "#two", "#three", "#a", "#b"]
    assert clean_changes({"title": " <b>Hi</b>  you ", "hashtags": []}) == \
        {"title": "bHi/b you", "hashtags": []}
    for bad in ({}, {"title": "  "}, {"path": "/etc"}):
        with pytest.raises(ValueError):
            clean_changes(bad)
    assert text_fields({}, "My VOD") == {"title": "My VOD", "description": "", "hashtags": ["#shorts"]}
    assert text_fields({"hashtags": []})["hashtags"] == []  # all removed on purpose
