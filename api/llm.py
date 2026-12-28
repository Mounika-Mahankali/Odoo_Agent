"""The LLM client: Groq (free tier) or OpenAI, chosen with LLM_PROVIDER in .env.

Both are called through the OpenAI SDK; only the key, model, address and rate limits differ.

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

# Per provider: display name, key variable, model variable and default, address, and rate-limit defaults.
PROVIDERS = {
    "groq": {"label": "Groq", "key": "GROQ_API_KEY", "model": "GROQ_MODEL", "default_model": "openai/gpt-oss-120b",
             "base_url": GROQ_BASE_URL, "tokens_per_minute": ("GROQ_TOKENS_PER_MINUTE", 8000),
             "batch_delay": ("GROQ_BATCH_DELAY_SECONDS", 20)},
    "openai": {"label": "OpenAI", "key": "OPENAI_API_KEY", "model": "OPENAI_MODEL", "default_model": "gpt-5.4-mini",
               "base_url": None, "tokens_per_minute": ("OPENAI_TOKENS_PER_MINUTE", 200000),
               "batch_delay": ("OPENAI_BATCH_DELAY_SECONDS", 0)},
}


def provider() -> str:
    name = os.environ.get("LLM_PROVIDER", "groq").strip().lower() or "groq"
    if name not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {', '.join(PROVIDERS)}, not {name!r}.")
    return name


def _settings() -> dict:
    return PROVIDERS[provider()]


def provider_label() -> str:
    """"Groq" or "OpenAI", for messages shown to the consultant."""
    return _settings()["label"]


def key_name() -> str:
    return _settings()["key"]


def api_key() -> str:
    return os.environ.get(key_name(), "").strip()


def model_name() -> str:
    settings = _settings()
    return os.environ.get(settings["model"], "").strip() or settings["default_model"]


def model_variable() -> str:
    return _settings()["model"]


def tokens_per_minute() -> int:
    name, default = _settings()["tokens_per_minute"]
    return int(os.environ.get(name, "") or default)


def batch_delay() -> float:
    name, default = _settings()["batch_delay"]
    return float(os.environ.get(name, "") or default)


def _with_json_word(messages: list[dict]) -> list[dict]:
    """OpenAI's JSON mode refuses a request whose messages never say "JSON"."""
    if any("json" in str(message.get("content") or "").lower() for message in messages):
        return messages
    messages = [dict(message) for message in messages]
    messages[0]["content"] = f"{messages[0].get('content') or ''}\n\nAnswer in JSON."
    return messages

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
        if (kwargs.get("response_format") or {}).get("type") == "json_object" and kwargs.get("messages"):
            kwargs["messages"] = _with_json_word(kwargs["messages"])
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


class LLMClient:
    """Drop-in for the parts of the OpenAI client this app uses: client.chat.completions.create(...)."""

    def __init__(self, api_key: str, *, timeout: float = 180, max_retries: int = 3,
                 fallbacks: list[str] | None = None, client: OpenAI | None = None):
        base = client or OpenAI(api_key=api_key, base_url=_settings()["base_url"], timeout=timeout,
                                max_retries=max_retries)
        # Fallback models are a Groq free-tier workaround; a paid OpenAI key has no daily model allowance.
        default = FALLBACK_MODELS if provider() == "groq" else []
        self.chat = SimpleNamespace(completions=_Completions(base, default if fallbacks is None else fallbacks))


GroqClient = LLMClient


def llm_client(api_key: str, *, timeout: float = 180, max_retries: int = 3) -> LLMClient:
    return LLMClient(api_key, timeout=timeout, max_retries=max_retries)


groq_client = llm_client
