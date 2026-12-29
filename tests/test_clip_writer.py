"""The title step: which of the LLM's titles is used, and what gets cleaned away."""

import pytest

from config import Config
from pipeline import clip_writer
from pipeline.clip_writer import is_corny, write_text

SAID = "Why is there a second door?\nThat's the backup door.\nThis is insane."


def _write(monkeypatch, used=None, **answer):
    answer = {"titles": ["that's the backup door"], "best_title": 1, "description": "", "hashtags": [],
              "hook_captions": [], **answer}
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
                          hook_captions=["An epic door"])
    assert text.description == "They forgot the reactor in Forts."
    assert text.hashtags == ["#forts", "#gaming"]
    assert text.hook_caption == ""
    assert "an older one" in prompt and "Forts VOD" in prompt and "backup door" in prompt


def test_hook_caption_says_something_new(monkeypatch):
    def caption(*options):
        return _write(monkeypatch, hook_captions=list(options))[0].hook_caption
    assert caption("Wait, what?", "the reactor is outside") == "the reactor is outside"
    assert caption("why is there a second door") == ""      # being said right then
    assert caption("That's the backup door") == ""          # also the title
    assert caption("count the players") == ""               # the prompt's own example
    assert caption() == "" and _write(monkeypatch, hook_captions=None)[0].hook_caption == ""


def test_the_writer_is_told_what_can_be_seen(monkeypatch):
    prompts = []
    monkeypatch.setattr(clip_writer, "generate_json", lambda c, p, s, t: prompts.append(p) or {})
    config = Config(work_dir="/tmp", output_dir="/tmp")
    write_text(config, SAID, shown=["12s: a man with a knife stands in the kitchen"])
    write_text(config, SAID)
    assert "12s: a man with a knife" in prompts[0] and "What can be seen" not in prompts[1]


def test_hashtags_only_name_the_game_being_played():
    tags = ["#mariokart", "#driving", "#Phasmophobia"]
    assert clip_writer._right_game(tags, "", "") == ["#driving"]
    assert clip_writer._right_game(tags, "spooky night", "Phasmophobia") == ["#driving", "#Phasmophobia"]
    assert clip_writer._right_game(tags, "Mario Kart with chat", "") == ["#mariokart", "#driving"]
