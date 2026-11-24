"""The one and only door to the Gemini API.

Every embedding and generation call in the project goes through this file, so
three protections apply everywhere:

1. Throttling: never send more requests (or embedding tokens) per minute than
   my free-tier limits allow.
2. Retry with exponential backoff on 429 / RESOURCE_EXHAUSTED and on temporary
   server errors, but give up right away when the *daily* quota is gone,
   because waiting a few seconds won't fix that.
3. An on-disk cache keyed by a hash of the input, so the same text never costs
   quota twice (handy when a long ingest or eval run crashes and restarts).
"""

import hashlib
import json
import logging
import os
import random
import re
import threading
import time
from collections import deque
from functools import lru_cache
from typing import Any, Callable

from google import genai
from google.genai import errors, types

from app.config import get_settings

log = logging.getLogger(__name__)

# Errors worth retrying: rate limited, or Google's side is briefly unhappy.
RETRY_CODES = {429, 500, 502, 503, 504}

# How many texts go into one embedding request. The API accepts up to 100,
# but my embedding TPM limit is low, so smaller batches spread the load.
EMBED_BATCH_SIZE = 50


class GeminiUnavailableError(Exception):
    """Gemini can't serve this right now, even after retrying (e.g. overloaded).

    Long scripts catch this to stop cleanly and resume later. The web app
    catches it to show a friendly "try again later" message.
    """


class GeminiQuotaError(GeminiUnavailableError):
    """The more specific case: my rate limit or daily quota is used up."""


# ---------------------------------------------------------------------------
# Throttling
# ---------------------------------------------------------------------------


class Throttle:
    """Sliding one-minute window: at most `rpm` requests and `tpm` tokens.

    Before each API call I call wait(). It sleeps just long enough that the
    call fits inside the limits, then records it.

    One API call can count as several requests: Gemini counts every text in
    an embedding batch as its own request (I measured this: 50 texts = 50
    requests). My first version counted a batch as 1 and got 429 errors.
    """

    def __init__(self, rpm: int, tpm: int = 0):
        self.rpm = rpm
        self.tpm = tpm  # 0 means "don't track tokens"
        self.sent: deque[tuple[float, int, int]] = deque()  # (time, requests, tokens)
        # The web server may handle requests on several threads at once.
        self.lock = threading.Lock()

    def wait(self, tokens: int = 0, requests: int = 1) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                # Forget calls that are more than a minute old.
                while self.sent and now - self.sent[0][0] >= 60:
                    self.sent.popleft()

                if self._fits(tokens, requests):
                    self.sent.append((now, requests, tokens))
                    return

                # Sleep until the oldest call leaves the window.
                pause = 60 - (now - self.sent[0][0]) + 0.1
            log.info("Throttling for %.1fs to stay under my rate limit", pause)
            time.sleep(pause)

    def _fits(self, tokens: int, requests: int) -> bool:
        if not self.sent:
            # Always let one call through, even a huge one, or we'd wait forever.
            return True
        used_requests = sum(r for _, r, _ in self.sent)
        if used_requests + requests > self.rpm:
            return False
        used_tokens = sum(t for _, _, t in self.sent)
        return self.tpm == 0 or used_tokens + tokens <= self.tpm


@lru_cache
def _gen_throttle(model: str) -> Throttle:
    """One throttle per model, because each model has its own rate limit."""
    s = get_settings()
    is_judge = model == s.judge_model and model != s.gen_model
    return Throttle(rpm=s.judge_rpm_limit if is_judge else s.rpm_limit)


@lru_cache
def _embed_throttle() -> Throttle:
    s = get_settings()
    return Throttle(rpm=s.embed_rpm_limit, tpm=s.embed_tpm_limit)


def estimate_tokens(text: str) -> int:
    """Rough token count: about 4 characters per token for English text.

    Good enough for throttling; I don't want an extra API call just to count.
    """
    return len(text) // 4 + 1


# ---------------------------------------------------------------------------
# Retry with backoff
# ---------------------------------------------------------------------------


def _is_daily_quota(err: errors.APIError) -> bool:
    """Google names its daily quotas like '...RequestsPerDayPerProject...'."""
    return err.code == 429 and "PerDay" in json.dumps(err.details, default=str)


def _quota_name(err: errors.APIError) -> str:
    """Which quota ran out, e.g. "GenerateRequestsPerDayPerProjectPerModel-FreeTier
    (gemini-3.6-flash)". With several models in play, that's the first thing I need."""
    raw = json.dumps(err.details, default=str)
    quota = re.search(r'"quotaId":\s*"([^"]+)"', raw)
    model = re.search(r'"model":\s*"([^"]+)"', raw)
    name = quota.group(1) if quota else "unknown quota"
    return f"{name} ({model.group(1)})" if model else name


def _server_delay(err: errors.APIError) -> float | None:
    """Gemini often says exactly how long to wait (e.g. "retryDelay": "37s")."""
    found = re.search(r'"retryDelay":\s*"([\d.]+)s"', json.dumps(err.details, default=str))
    return float(found.group(1)) if found else None


def call_with_retry(
    call: Callable[[], Any],
    throttle: Throttle,
    tokens: int = 0,
    requests: int = 1,
    max_tries: int = 6,
) -> Any:
    """Run `call()` politely: throttle first, then retry on rate limits.

    max_tries is low (1-2) in the web app, where a visitor shouldn't wait a
    minute, and higher in the offline ingest/eval scripts, where waiting is fine.
    """
    for attempt in range(1, max_tries + 1):
        throttle.wait(tokens, requests)
        try:
            return call()
        except errors.APIError as err:
            if err.code not in RETRY_CODES:
                raise  # a real bug (bad request, wrong model name): fail loudly
            if _is_daily_quota(err):
                raise GeminiQuotaError(f"Daily Gemini quota used up: {_quota_name(err)}. Try again tomorrow.") from err
            if attempt == max_tries:
                if err.code == 429:
                    raise GeminiQuotaError("Gemini rate limit hit. Try again in a minute.") from err
                raise GeminiUnavailableError(f"Gemini is unavailable right now (HTTP {err.code}).") from err

            # Exponential backoff: 2s, 4s, 8s... capped at 60s, plus a little
            # random jitter so parallel callers don't retry in lockstep.
            delay = _server_delay(err) or min(60, 2**attempt)
            delay += random.uniform(0, 1)
            log.warning("Gemini %s (attempt %d/%d), retrying in %.1fs", err.code, attempt, max_tries, delay)
            time.sleep(delay)


# ---------------------------------------------------------------------------
# On-disk cache
# ---------------------------------------------------------------------------


def cache_key(kind: str, **parts: Any) -> str:
    """Hash everything that affects the output (model, text, settings)."""
    raw = json.dumps({"kind": kind, **parts}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_path(key: str) -> str | None:
    folder = get_settings().cache_dir
    if not folder:
        return None  # cache switched off (e.g. on the server)
    # Split into 256 subfolders so no single folder gets thousands of files.
    return os.path.join(folder, key[:2], key + ".json")


def cache_get(key: str) -> Any | None:
    path = _cache_path(key)
    if path is None or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cache_put(key: str, value: Any) -> None:
    path = _cache_path(key)
    if path is None:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Write to a temp file, then rename: a crash mid-write can't leave a
    # half-written (corrupt) cache entry behind.
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Public helpers: embed() and generate()
# ---------------------------------------------------------------------------


@lru_cache
def get_client() -> genai.Client:
    key = get_settings().gemini_api_key
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set. Copy .env.example to .env and fill it in.")
    # 60s timeout so a hung request doesn't hang my whole script.
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=60_000))


def _require(value: str, name: str) -> str:
    if not value:
        raise RuntimeError(f"{name} is not set. Run scripts/check_gemini.py and pick a model.")
    return value


def _embed_key(text: str, task_type: str | None, model: str) -> str:
    return cache_key("embed", model=model, task=task_type, dim=get_settings().embed_dim or None, text=text)


def is_cached(text: str, task_type: str | None = None) -> bool:
    """Has this exact text already been embedded? (Lets index.py estimate the work left.)"""
    model = _require(get_settings().embed_model, "EMBED_MODEL")
    return cache_get(_embed_key(text, task_type, model)) is not None


def embed(
    texts: list[str],
    task_type: str | None = None,
    model: str | None = None,
    max_tries: int = 6,
) -> list[list[float]]:
    """Embed a list of texts and return one vector per text, in the same order.

    task_type is e.g. "RETRIEVAL_DOCUMENT" for chunks and "RETRIEVAL_QUERY" for
    questions. Texts already in the cache cost nothing.
    """
    s = get_settings()
    model = _require(model or s.embed_model, "EMBED_MODEL")
    dim = s.embed_dim or None

    vectors: list[list[float] | None] = [None] * len(texts)
    keys = [_embed_key(t, task_type, model) for t in texts]

    # First pass: fill in whatever the cache already has.
    missing = []
    for i, key in enumerate(keys):
        vectors[i] = cache_get(key)
        if vectors[i] is None:
            missing.append(i)

    # Second pass: ask the API for the rest, in batches.
    config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=dim)
    for start in range(0, len(missing), EMBED_BATCH_SIZE):
        batch = missing[start : start + EMBED_BATCH_SIZE]
        batch_texts = [texts[i] for i in batch]
        tokens = sum(estimate_tokens(t) for t in batch_texts)

        response = call_with_retry(
            lambda: get_client().models.embed_content(model=model, contents=batch_texts, config=config),
            throttle=_embed_throttle(),
            tokens=tokens,
            requests=len(batch_texts),  # Gemini counts each text as one request
            max_tries=max_tries,
        )
        for i, emb in zip(batch, response.embeddings):
            vectors[i] = list(emb.values)
            cache_put(keys[i], vectors[i])

    return vectors  # type: ignore[return-value]  (every slot is filled by now)


def generate(
    prompt: str,
    system: str | None = None,
    temperature: float = 0.2,
    json_mode: bool = False,
    model: str | None = None,
    max_tries: int = 6,
) -> str:
    """Generate text for a prompt. Same inputs -> cached answer, no API call.

    `model` lets the eval scripts use a different model (e.g. for judging)
    while the app sticks with GEN_MODEL.
    """
    s = get_settings()
    model = _require(model or s.gen_model, "GEN_MODEL")

    key = cache_key("gen", model=model, system=system, temp=temperature, json=json_mode, prompt=prompt)
    cached = cache_get(key)
    if cached is not None:
        return cached

    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        response_mime_type="application/json" if json_mode else None,
    )
    response = call_with_retry(
        lambda: get_client().models.generate_content(model=model, contents=prompt, config=config),
        throttle=_gen_throttle(model),
        tokens=estimate_tokens(prompt),
        max_tries=max_tries,
    )

    text = response.text or ""
    # Don't cache empty replies (e.g. a safety block), so a later run can retry.
    if text:
        cache_put(key, text)
    return text
