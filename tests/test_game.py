"""The game's hashtag: found from the VOD's title, corrected per VOD."""

import pytest

import web_server
from clip_text import game_tag, with_game
from config import Config
from pipeline import game_finder
from pipeline.exceptions import LLMScoringError
from pipeline.game_finder import find_game
from tests.test_web_server_persistence import _done_job, client, server  # noqa: F401


def _find(monkeypatch, title, words="", game="", known=(), llm=True, error=False):
    def fake(*args):
        assert llm, "asked the LLM although it's off"
        if error:
            raise LLMScoringError("no")
        return {"words": words, "game": game}
    monkeypatch.setattr(game_finder, "generate_json", fake)
    return find_game(Config(work_dir="/tmp", output_dir="/tmp", llm_enabled=llm), title, list(known))


def test_the_game_has_to_be_named_in_the_title(monkeypatch):
    assert _find(monkeypatch, "PHASMO with the boys!", "Phasmo", "Phasmophobia") == "Phasmophobia"
    assert _find(monkeypatch, "we are so scared", "phasmo", "Phasmophobia") == ""
    assert _find(monkeypatch, "we are so scared", "", "Phasmophobia") == ""
    assert _find(monkeypatch, "phasmo again", "Phasmophobia", "Phasmophobia") == "Phasmophobia"
    assert _find(monkeypatch, "who broke my door", "broke", "Empty") == ""
    assert _find(monkeypatch, "PHASMO", error=True) == ""


def test_a_known_game_needs_no_llm(monkeypatch):
    known = ["Forts", "Red Dead", "Red Dead Redemption 2"]
    assert _find(monkeypatch, "red dead redemption 2 - part 4", known=known, llm=False) == "Red Dead Redemption 2"
    assert _find(monkeypatch, "Comforts of home", known=known, llm=False) == ""


def test_the_hashtag_is_first_once_and_replaces_the_old_one():
    assert game_tag("Tom Clancy's Rainbow Six® Siege") == "#tomclancysrainbowsixsiege"
    assert with_game(["#fyp", "#Forts"], "Forts") == ["#forts", "#fyp"]
    assert with_game(["#forts", "#fyp"], "Phasmophobia", "Forts") == ["#phasmophobia", "#fyp"]
    assert with_game(["#forts", "#fyp"], "", "Forts") == ["#fyp"]
    assert with_game(None, "Forts") == ["#forts", "#shorts"]
    assert with_game(None, "") is None
    assert len(with_game([f"#t{i}" for i in range(15)], "Forts")) == 15


def test_correcting_it_changes_the_vods_clips_and_survives_a_restart(server, client):  # noqa: F811
    job = _done_job(server, n=3)
    other = _done_job(server, n=1, job_id="job-2")
    job.game = "Forts"
    for clip in job.result_clips:
        clip.update(hashtags=["#forts", "#fyp"], discord_message_id="5")
    job.result_clips[2]["uploaded_at"] = 5.0
    ids = [c["clip_id"] for c in job.result_clips]
    body = client.post(f"/api/clips/{ids[0]}/game", json={"game": " Phasmophobia "}).get_json()
    assert [c["hashtags"][0] for c in body["clips"]] == ["#phasmophobia", "#phasmophobia", "#forts"]
    assert {c["game"] for c in body["clips"]} == {"Phasmophobia"}
    assert job.result_clips[1]["discord_sync"] and not job.result_clips[2].get("discord_sync")
    assert other.result_clips[0].get("hashtags") is None
    with web_server._jobs_lock:
        web_server._jobs.clear()
    web_server._load_jobs_from_store()
    assert web_server._get_job("job-1").game == "Phasmophobia"
    assert client.post(f"/api/clips/{ids[0]}/game", json={"game": "!!!"}).status_code == 400
    assert client.post("/api/clips/nope/game", json={"game": "Forts"}).status_code == 404


def test_the_bot_can_correct_it(server, client, monkeypatch):  # noqa: F811
    monkeypatch.setenv("VOD2SHORTS_API_TOKEN", "k")
    job = _done_job(server)
    url = f"/api/bot/clips/{job.result_clips[0]['clip_id']}/game"
    body = client.post(url, json={"game": "Lethal Company"}, headers={"Authorization": "Bearer k"}).get_json()
    assert (body["game"], body["tag"]) == ("Lethal Company", "#lethalcompany")
    assert job.result_clips[1]["hashtags"] == ["#lethalcompany", "#shorts"]
