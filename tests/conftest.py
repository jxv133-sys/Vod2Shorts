"""Shared pytest fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session", autouse=True)
def _no_saved_answers():
    """Faked LLM answers must not be saved for real runs, or for other tests."""
    from pipeline import answer_cache
    answer_cache.enabled = False


@pytest.fixture
def saved_answers(monkeypatch):
    from pipeline import answer_cache
    monkeypatch.setattr(answer_cache, "enabled", True)
    return answer_cache


@pytest.fixture(scope="session")
def semantic_model():
    """Load the sentence-transformers model once, or skip the test.

    Semantic-dedup tests need the optional ``sentence-transformers`` package
    and a one-time model download from Hugging Face; skip (rather than fail)
    when either is unavailable, e.g. offline or in a minimal install.
    """
    pytest.importorskip("sentence_transformers")
    from pipeline.semantic_dedup import _get_model

    try:
        return _get_model()
    except Exception as exc:  # network/proxy errors, missing model files
        pytest.skip(f"sentence-transformers model unavailable: {exc}")
