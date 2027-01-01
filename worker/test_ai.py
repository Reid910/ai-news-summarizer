"""Unit tests for ai.py: no network calls."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from openai import InternalServerError, RateLimitError

import ai


def _rate_limit():
    req = httpx.Request("POST", "https://example.com")
    return RateLimitError("quota", response=httpx.Response(429, request=req), body=None)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(ai.time, "sleep", lambda s: None)
    ai.reset_quota()
    yield
    ai.reset_quota()


def test_retries_then_succeeds():
    fn = MagicMock(side_effect=[_rate_limit(), "ok"])
    assert ai._call(ai._embed_throttle, fn) == "ok"
    assert not ai.quota_exhausted()


def test_stops_calling_after_limit_persists():
    fn = MagicMock(side_effect=_rate_limit())
    with pytest.raises(ai.QuotaExhausted):
        ai._call(ai._embed_throttle, fn)
    assert fn.call_count == 3 and ai.quota_exhausted()
    with pytest.raises(ai.QuotaExhausted):
        ai._call(ai._embed_throttle, fn)
    assert fn.call_count == 3


def test_server_errors_retry_without_ending_the_run():
    req = httpx.Request("POST", "https://example.com")
    err = InternalServerError("busy", response=httpx.Response(503, request=req), body=None)
    assert ai._call(ai._embed_throttle, MagicMock(side_effect=[err, "ok"])) == "ok"
    with pytest.raises(InternalServerError):
        ai._call(ai._embed_throttle, MagicMock(side_effect=err))
    assert not ai.quota_exhausted()


def test_empty_summary_is_an_error(monkeypatch):
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=None), finish_reason="length")])
    monkeypatch.setattr(ai, "_client", client)
    with pytest.raises(ValueError, match="length"):
        ai.complete("x")
