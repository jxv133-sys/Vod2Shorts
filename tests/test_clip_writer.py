"""The title step: which of the LLM's titles is used, and what gets cleaned away."""

import pytest

from config import Config
from pipeline import clip_writer
from pipeline.clip_writer import is_corny, write_text

SAID = "Why is there a second door?\nThat's the backup door.\nThis is insane."


def _write(monkeypatch, used=None, **answer):
    answer = {"titles": ["that's the backup door"], "best_title": 1, "description": "", "hashtags": [],
              "hook_caption": "", **answer}
    prompts = []

    def fake(config, prompt, schema, temperature):
        prompts.append(prompt)
        return answer
    monkeypatch.setattr(clip_writer, "generate_json", fake)
    return write_text(Config(work_dir="/tmp", output_dir="/tmp"), SAID, "funny", "Forts VOD", used), prompts[0]


@pytest.mark.parametrize("text, corny", [
    ("two doors and no reactor", False),
    ("this is insane", False),                      # they really said it
    ("EPIC base fail", True),
    ("The Door Dilemma: Base Building Gone Wrong", True),
    ("he built a second door 😂", True),
    ("wait for it", True),
    ("it's 3:00 and he's still digging", False),
])
def test_is_corny(text, corny):
    assert is_corny(text, SAID) is corny


def test_the_favourite_is_used_unless_it_is_corny_too_long_or_taken(monkeypatch):
    titles = ["the most epic door ever", "that's the backup door", "two doors and no reactor"]
    assert _write(monkeypatch, titles=titles, best_title=3)[0].title == "two doors and no reactor"
    assert _write(monkeypatch, titles=titles, best_title=1)[0].title == "that's the backup door"
    assert _write(monkeypatch, titles=titles, best_title=1,
                  used=["That's the backup door"])[0].title == "two doors and no reactor"
    assert _write(monkeypatch, titles=["a b c d e f g h i j k l m", "short one"])[0].title == "short one"
    assert _write(monkeypatch, titles=["tunnel vision”, “four hours”]", "short one"])[0].title == "short one"
    # One of the prompt's own examples, copied
    assert _write(monkeypatch, titles=["the trap works", "short one"])[0].title == "short one"
    assert _write(monkeypatch, titles=["defeat", "nobody at the base"])[0].title == "nobody at the base"
    # Only corny ones: better than none
    assert _write(monkeypatch, titles=["epic door"], best_title="?")[0].title == "epic door"
    assert _write(monkeypatch, titles=None)[0].title == ""


def test_titles_are_tidied(monkeypatch):
    for raw, clean in [('"The Backup Door Has A Door."', "The backup door has a door"),
                       ("two doors #forts", "two doors"), ("WHY IS THERE A DOOR", "WHY IS THERE A DOOR"),
                       ("congratulations...", "congratulations...")]:
        assert _write(monkeypatch, titles=[raw])[0].title == clean


def test_description_loses_sales_talk(monkeypatch):
    text, prompt = _write(monkeypatch, used=["an older one"], hashtags=["forts", "#gaming"],
                          description="They forgot the reactor in Forts. Watch until the end! An epic fail.",
                          hook_caption="An epic door")
    assert text.description == "They forgot the reactor in Forts."
    assert text.hashtags == ["#forts", "#gaming"]
    assert text.hook_caption == ""
    assert "an older one" in prompt and "Forts VOD" in prompt and "backup door" in prompt
