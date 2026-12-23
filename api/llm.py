"""Groq client that moves to another model when one model's daily allowance is used up.

On Groq's free tier each model has its own daily token and request limits. When the configured
model returns a daily-limit error, the call is retried on the next model in GROQ_FALLBACK_MODELS
(same account, same key), and that model is skipped until the time Groq says its quota recovers.
Per-minute limits are not daily limits: those are left to the SDK's normal retry and backoff.
"""

from __future__ import annotations

import os
import re
import threading
import time
from types import SimpleNamespace

from openai import OpenAI, RateLimitError


GROQ_BASE_URL = "https://api.groq.com/openai/v1"
FALLBACK_MODELS = [
    model.strip()
    for model in os.environ.get("GROQ_FALLBACK_MODELS", "").split(",")
    if model.strip()
]
DEFAULT_PAUSE_SECONDS = 3600

_exhausted_until: dict[str, float] = {}
_lock = threading.Lock()


def is_daily_limit(error: Exception) -> bool:
    text = str(error)
    return isinstance(error, RateLimitError) and ("per day" in text or "(TPD)" in text or "(RPD)" in text)


def retry_after_seconds(error: Exception) -> float:
    """Parse Groq's "Please try again in 1h2m3.4s" (any of the parts may be missing)."""
    match = re.search(r"try again in ((?:\d+h)?(?:\d+m)?(?:[\d.]+s)?)", str(error))
    if not match or not match.group(1):
        return DEFAULT_PAUSE_SECONDS
    seconds = 0.0
    for value, unit in re.findall(r"([\d.]+)([hms])", match.group(1)):
        seconds += float(value) * {"h": 3600, "m": 60, "s": 1}[unit]
    return seconds or DEFAULT_PAUSE_SECONDS


def exhausted_models() -> dict[str, float]:
    now = time.time()
    with _lock:
        return {model: until for model, until in _exhausted_until.items() if until > now}


class _Completions:
    def __init__(self, client: OpenAI, fallbacks: list[str]):
        self._client = client
        self._fallbacks = fallbacks

    def create(self, *, model: str, **kwargs):
        candidates = list(dict.fromkeys([model, *self._fallbacks]))
        available = [name for name in candidates if name not in exhausted_models()] or [model]
        last_error: Exception | None = None
        for name in available:
            try:
                return self._client.chat.completions.create(model=name, **kwargs)
            except RateLimitError as error:
                if not is_daily_limit(error):
                    raise
                with _lock:
                    _exhausted_until[name] = time.time() + retry_after_seconds(error)
                last_error = error
        raise last_error  # type: ignore[misc]


class GroqClient:
    """Drop-in for the parts of the OpenAI client this app uses: client.chat.completions.create(...)."""

    def __init__(self, api_key: str, *, timeout: float = 180, max_retries: int = 3,
                 fallbacks: list[str] | None = None, client: OpenAI | None = None):
        base = client or OpenAI(api_key=api_key, base_url=GROQ_BASE_URL, timeout=timeout, max_retries=max_retries)
        self.chat = SimpleNamespace(completions=_Completions(base, FALLBACK_MODELS if fallbacks is None else fallbacks))


def groq_client(api_key: str, *, timeout: float = 180, max_retries: int = 3) -> GroqClient:
    return GroqClient(api_key, timeout=timeout, max_retries=max_retries)
