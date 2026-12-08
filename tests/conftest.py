"""Shared pytest fixtures."""

from __future__ import annotations

import pytest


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
