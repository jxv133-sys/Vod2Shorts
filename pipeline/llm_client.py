"""One call to the Ollama server that returns a JSON object."""

from __future__ import annotations

import json
import logging
import re

import requests

from config import Config
from pipeline import gpu_turn
from pipeline.exceptions import LLMScoringError

logger = logging.getLogger(__name__)

# A 27B model answering several queued requests can take a while
TIMEOUT_SECONDS = 240


def _parse_object(text: str) -> dict:
    """The JSON object in *text*, ignoring reasoning or code fences around it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise LLMScoringError(f"The LLM didn't answer with JSON: {text[:200]!r}")
    try:
        data = json.loads(text[start:end + 1], strict=False)  # a raw line break in a string is fine
    except ValueError as exc:
        raise LLMScoringError(f"The LLM answered with broken JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMScoringError("The LLM answered with JSON that isn't an object")
    return data


def generate_json(config: Config, prompt: str, schema: dict, temperature: float = 0.3,
                  model: str = "", images: list[str] | None = None,
                  longest: int = 0) -> dict:
    """Ask the model for an object matching *schema*.

    *model* replaces the configured LLM; *images* are base64 pictures to look at.
    *longest* is the most tokens the answer may take, for models that can get stuck.

    ``think`` is off because reasoning models otherwise spend minutes per clip.
    Servers that reject ``think`` or a schema get one plain retry.

    Raises:
        LLMScoringError: the server can't be reached or the answer isn't JSON.
    """
    payload = {"model": model or config.llm_model, "prompt": prompt, "stream": False,
               "format": schema, "think": False,
               "options": {"temperature": temperature, "num_ctx": 8192}}
    if images:
        payload["images"] = images
    if longest:
        payload["options"]["num_predict"] = longest
    try:
        response = gpu_turn.post(config.llm_endpoint, json=payload, timeout=TIMEOUT_SECONDS)
        if response.status_code == 400:
            payload.pop("think")
            payload["format"] = "json"
            response = gpu_turn.post(config.llm_endpoint, json=payload, timeout=TIMEOUT_SECONDS)
    except requests.RequestException as exc:
        raise LLMScoringError(f"LLM request to {config.llm_endpoint} failed: {exc}") from exc
    if response.status_code != 200:
        raise LLMScoringError(f"LLM server answered {response.status_code}: {response.text[:200]}")
    try:
        text = str(response.json().get("response", ""))
    except (ValueError, AttributeError) as exc:
        raise LLMScoringError("LLM server sent an unreadable answer") from exc
    return _parse_object(text)
