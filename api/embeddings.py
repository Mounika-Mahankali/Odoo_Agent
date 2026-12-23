"""Hosted semantic embeddings (Cohere trial by default; Hugging Face optional)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Sequence

from openai import OpenAI, OpenAIError


PROVIDER = os.environ.get("EMBEDDING_PROVIDER", "cohere").strip().lower()
if PROVIDER == "cohere":
    MODEL = os.environ.get("COHERE_EMBEDDING_MODEL", "embed-english-light-v3.0")
    DIMENSIONS = 384
elif PROVIDER == "huggingface":
    MODEL = os.environ.get("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    DIMENSIONS = 384
else:
    raise RuntimeError("EMBEDDING_PROVIDER must be 'cohere' or 'huggingface'.")

MODEL_ID = f"{PROVIDER}:{MODEL}"
BATCH_SIZE = int(os.environ.get("EMBEDDING_BATCH_SIZE", "64"))
COHERE_TOKEN_BUDGET_PER_MINUTE = int(os.environ.get("COHERE_TOKEN_BUDGET_PER_MINUTE", "80000"))
_cohere_token_events: deque[tuple[float, int]] = deque()


class EmbeddingConfigurationError(RuntimeError):
    """Raised when hosted embedding credentials are missing."""


class EmbeddingProviderError(RuntimeError):
    """Raised when a hosted embedding provider rejects or fails a request."""


class EmbeddingRateLimitError(EmbeddingProviderError):
    """Raised when the hosted provider returns a rate-limit response."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


def _cohere_embed(texts: Sequence[str], input_type: str) -> list[list[float]]:
    api_key = os.environ.get("COHERE_API_KEY", "").strip()
    if not api_key:
        raise EmbeddingConfigurationError("COHERE_API_KEY is not configured. Add your Cohere trial API key to .env.")
    payload = json.dumps({
        "model": MODEL,
        "texts": list(texts),
        "input_type": input_type,
        "embedding_types": ["float"],
        "truncate": "END",
    }).encode("utf-8")
    request = urllib.request.Request(
        "https://api.cohere.com/v2/embed",
        data=payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:1000]
        if error.code == 429:
            raw_retry_after = error.headers.get("Retry-After")
            try:
                retry_after = float(raw_retry_after) if raw_retry_after else None
            except ValueError:
                retry_after = None
            raise EmbeddingRateLimitError(f"Cohere rate limit reached: {detail}", retry_after) from error
        raise EmbeddingProviderError(f"Cohere embedding request failed (HTTP {error.code}): {detail}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise EmbeddingProviderError(f"Could not reach Cohere embedding API: {error}") from error

    vectors = result.get("embeddings", {}).get("float")
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise EmbeddingProviderError("Cohere returned an incomplete embedding response.")
    return vectors


def _throttle_cohere(texts: Sequence[str]) -> None:
    """Stay below Cohere trial TPM using a conservative character/token estimate."""
    estimated_tokens = max(1, sum(max(1, (len(text) + 2) // 3) for text in texts))
    if estimated_tokens > COHERE_TOKEN_BUDGET_PER_MINUTE:
        raise EmbeddingProviderError(
            f"This embedding batch is estimated at {estimated_tokens} tokens, above the configured "
            f"per-minute budget of {COHERE_TOKEN_BUDGET_PER_MINUTE}. Lower EMBEDDING_BATCH_SIZE."
        )
    while _cohere_token_events:
        now = time.monotonic()
        while _cohere_token_events and now - _cohere_token_events[0][0] >= 60:
            _cohere_token_events.popleft()
        used = sum(tokens for _timestamp, tokens in _cohere_token_events)
        if used + estimated_tokens <= COHERE_TOKEN_BUDGET_PER_MINUTE:
            break
        pause = max(0.1, 60 - (now - _cohere_token_events[0][0]) + 0.1)
        print(f"Pacing Cohere requests to stay under its trial token limit; waiting {pause:.0f}s.", flush=True)
        time.sleep(pause)
    _cohere_token_events.append((time.monotonic(), estimated_tokens))


def _cohere_embed_with_retry(texts: Sequence[str], input_type: str) -> list[list[float]]:
    for attempt in range(6):
        _throttle_cohere(texts)
        try:
            return _cohere_embed(texts, input_type)
        except EmbeddingRateLimitError as error:
            if attempt == 5:
                raise
            pause = max(60.0, error.retry_after or 0.0)
            print(f"Cohere returned 429. Waiting {pause:.0f}s before retry {attempt + 1}/5.", flush=True)
            time.sleep(pause)
    raise AssertionError("unreachable")


def _huggingface_embed(texts: Sequence[str]) -> list[list[float]]:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise EmbeddingConfigurationError("HF_TOKEN is not configured.")
    client = OpenAI(base_url="https://router.huggingface.co/v1", api_key=token, max_retries=2, timeout=90)
    try:
        response = client.embeddings.create(model=MODEL, input=list(texts))
    except OpenAIError as error:
        raise EmbeddingProviderError(f"Hugging Face embedding request failed: {error}") from error
    vectors: list[list[float] | None] = [None] * len(texts)
    for item in response.data:
        vectors[item.index] = item.embedding
    if any(vector is None for vector in vectors):
        raise EmbeddingProviderError("Hugging Face returned an incomplete embedding response.")
    return [vector for vector in vectors if vector is not None]


def embed_texts(texts: Sequence[str], *, input_type: str) -> list[list[float]]:
    """Create semantically aligned vectors through the selected hosted provider."""
    if not texts:
        return []
    if input_type not in {"search_document", "search_query"}:
        raise ValueError("input_type must be 'search_document' or 'search_query'.")

    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = list(texts[start : start + BATCH_SIZE])
        if PROVIDER == "cohere":
            vectors.extend(_cohere_embed_with_retry(batch, input_type))
        else:
            vectors.extend(_huggingface_embed(batch))

    if any(len(vector) != DIMENSIONS for vector in vectors):
        raise EmbeddingProviderError(f"Embedding model {MODEL_ID!r} returned vectors other than {DIMENSIONS} dimensions.")
    return vectors


def vector_literal(vector: Sequence[float]) -> str:
    """Serialize a vector for pgvector's text input syntax."""
    return "[" + ",".join(format(float(value), ".9g") for value in vector) + "]"
