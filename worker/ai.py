"""All AI calls go through here: Gemini's free tier, via its OpenAI-compatible endpoint."""
import threading
import time

from openai import InternalServerError, OpenAI, RateLimitError

from config import (
    GEMINI_API_KEY, GEMINI_BASE_URL, SUMMARY_MODEL, EMBEDDING_MODEL,
    EMBEDDING_DIMENSIONS, AI_MIN_INTERVAL_SECONDS,
)

_client = OpenAI(api_key=GEMINI_API_KEY or "missing", base_url=GEMINI_BASE_URL, max_retries=0)

RETRY_DELAYS = (20, 60)


class QuotaExhausted(Exception):
    """Still rate limited after waiting: most likely the daily free limit."""


class _Throttle:
    """Spaces out calls across the feed threads to stay under the per-minute limit."""

    def __init__(self, interval: float):
        self._interval = interval
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self):
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self._interval
        time.sleep(start - now)


_chat_throttle = _Throttle(AI_MIN_INTERVAL_SECONDS)
_embed_throttle = _Throttle(AI_MIN_INTERVAL_SECONDS / 4)
_exhausted = threading.Event()


def quota_exhausted() -> bool:
    return _exhausted.is_set()


def reset_quota():
    _exhausted.clear()


def _call(throttle: _Throttle, fn):
    for delay in (*RETRY_DELAYS, None):
        if _exhausted.is_set():
            raise QuotaExhausted("AI limit reached earlier in this run")
        throttle.wait()
        try:
            return fn()
        except RateLimitError as e:
            if delay is None:
                _exhausted.set()
                raise QuotaExhausted(str(e)[:300]) from e
            print(f"  [rate-limit] waiting {delay}s")
            time.sleep(delay)
        except InternalServerError:
            if delay is None:
                raise
            time.sleep(delay)


def complete(prompt: str) -> str:
    resp = _call(_chat_throttle, lambda: _client.chat.completions.create(
        model=SUMMARY_MODEL,
        messages=[{"role": "user", "content": prompt}],
        # Gemini 3+ can't turn thinking off, and thinking counts toward the token limit.
        reasoning_effort="minimal",
        max_completion_tokens=1000,
    ))
    text = (resp.choices[0].message.content or "").strip()
    if not text:
        raise ValueError(f"empty AI response (finish_reason={resp.choices[0].finish_reason})")
    return text


def embed(text: str) -> list:
    resp = _call(_embed_throttle, lambda: _client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=f"task: sentence similarity | query: {text[:2000]}",
        dimensions=EMBEDDING_DIMENSIONS,
    ))
    return resp.data[0].embedding
