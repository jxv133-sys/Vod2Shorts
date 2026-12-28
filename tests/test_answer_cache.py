"""Reusing slow answers on the next run (pipeline/answer_cache.py)."""

from unittest.mock import patch

import pytest

from config import Config
from pipeline import scorer
from pipeline.hook_detector import detect_hooks
from pipeline.models import Segment


class Ollama:
    """Stands in for gpu_turn.post and counts the calls."""

    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def __call__(self, url, json, timeout):
        self.prompts.append(json["prompt"])
        return self

    status_code = 200

    def json(self):
        return {"response": self.answer}


@pytest.fixture
def ask(monkeypatch):
    def use(answer):
        ollama = Ollama(answer)
        monkeypatch.setattr("pipeline.gpu_turn.post", ollama)
        return ollama
    return use


def _config(tmp_path, **kw):
    return Config(work_dir=str(tmp_path), cache_dir=str(tmp_path / "cache"), llm_enabled=True, **kw)


def test_the_same_question_is_asked_once(tmp_path, ask, saved_answers):
    ollama = ask("SCORE: 7")
    assert [scorer._call_llm(_config(tmp_path), "rate this") for _ in range(2)] == ["SCORE: 7"] * 2
    assert len(ollama.prompts) == 1
    scorer._call_llm(_config(tmp_path), "rate that")
    scorer._call_llm(_config(tmp_path, llm_model="other"), "rate this")
    scorer._call_llm(_config(tmp_path, use_cache=False), "rate this")
    assert len(ollama.prompts) == 4


@pytest.mark.parametrize("bad", ["", "I can't rate that"])
def test_a_useless_answer_is_asked_for_again(tmp_path, ask, saved_answers, bad):
    ollama = ask(bad)
    for _ in range(2):
        scorer._call_llm(_config(tmp_path), "rate this", usable=r"SCORE:\s*\d")
    assert len(ollama.prompts) == 2


def test_hooks_are_reused_and_plain_lines_never_reach_the_llm(tmp_path, ask, saved_answers):
    ollama = ask("9")
    lines = [Segment(0, 3, "we walked over to the other side"), Segment(3, 6, "why did he do that to us")]
    first = detect_hooks(_config(tmp_path), lines, window_size=1, stride=1)
    assert [h.start_time for h in first] == [3] and len(ollama.prompts) == 1
    assert detect_hooks(_config(tmp_path), lines, window_size=1, stride=1) == first
    assert len(ollama.prompts) == 1


def test_a_failed_hook_call_is_not_saved(tmp_path, ask, saved_answers):
    lines = [Segment(0, 3, "why did he do that to us")]
    ask("no idea")
    assert detect_hooks(_config(tmp_path), lines, window_size=1) == []
    ask("9")
    assert len(detect_hooks(_config(tmp_path), lines, window_size=1)) == 1


def test_old_answers_go_and_a_broken_file_is_no_problem(tmp_path, saved_answers):
    config = _config(tmp_path)
    with patch("pipeline.answer_cache.time.time", return_value=1000.0):
        saved_answers.remember(config, "old", "a")
    assert saved_answers.recall(config, "a") == "old"      # using it keeps it
    saved_answers.remember(config, "new", "b")
    assert saved_answers.recall(config, "a") == "old"
    with patch("pipeline.answer_cache.time.time", return_value=1e12):
        saved_answers.remember(config, "later", "c")
    assert saved_answers.recall(config, "a") is None
    (tmp_path / "cache" / "answers.db").write_bytes(b"not a database" * 100)
    saved_answers.remember(config, "x", "d")
    assert saved_answers.recall(config, "d") is None
