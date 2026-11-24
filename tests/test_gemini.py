"""Offline tests for the Gemini helper: no API key or network needed.

I fake the clock and the API errors so the tests run in milliseconds.
"""

import pytest
from google.genai import errors

from app import gemini
from app.config import get_settings


class FakeClock:
    """Stands in for time.monotonic / time.sleep so tests don't really wait."""

    def __init__(self):
        self.now = 0.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(gemini.time, "monotonic", fake.monotonic)
    monkeypatch.setattr(gemini.time, "sleep", fake.sleep)
    return fake


def rate_limit_error(per_day: bool = False, retry_delay: str | None = None) -> errors.ClientError:
    """Build a 429 shaped like the ones the Gemini API returns."""
    quota = "GenerateRequestsPerDayPerProjectPerModel-FreeTier" if per_day else "GenerateRequestsPerMinute"
    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": quota}]}]
    if retry_delay:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay})
    body = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota", "details": details}}
    return errors.ClientError(429, body)


# --- Throttle ---------------------------------------------------------------


def test_throttle_lets_rpm_requests_through_then_waits(clock):
    t = gemini.Throttle(rpm=3)
    for _ in range(3):
        t.wait()
    assert clock.slept == []  # first 3 go straight through

    t.wait()  # the 4th has to wait for the first to leave the 60s window
    assert clock.slept and 59 < sum(clock.slept) < 61


def test_throttle_respects_token_budget(clock):
    t = gemini.Throttle(rpm=100, tpm=1000)
    t.wait(tokens=800)
    t.wait(tokens=800)  # 1600 > 1000, so this one waits
    assert sum(clock.slept) > 59


def test_throttle_counts_each_text_in_a_batch(clock):
    # Gemini counts a batch of 50 texts as 50 requests.
    t = gemini.Throttle(rpm=90)
    t.wait(requests=50)
    assert clock.slept == []
    t.wait(requests=50)  # 100 > 90, so this batch has to wait for the window
    assert sum(clock.slept) > 59


def test_throttle_never_blocks_a_single_oversized_request(clock):
    t = gemini.Throttle(rpm=10, tpm=100)
    t.wait(tokens=5000)  # bigger than the whole budget, but the window is empty
    assert clock.slept == []


# --- Retry ------------------------------------------------------------------


def test_retry_recovers_after_rate_limit(clock):
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise rate_limit_error()
        return "ok"

    result = gemini.call_with_retry(flaky, gemini.Throttle(rpm=100))
    assert result == "ok"
    assert len(calls) == 3


def test_retry_uses_server_suggested_delay(clock):
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise rate_limit_error(retry_delay="37s")
        return "ok"

    gemini.call_with_retry(flaky, gemini.Throttle(rpm=100))
    assert 37 <= clock.slept[0] < 38  # 37s plus up to 1s of jitter


def test_daily_quota_fails_fast(clock):
    def always_out():
        raise rate_limit_error(per_day=True)

    with pytest.raises(gemini.GeminiQuotaError):
        gemini.call_with_retry(always_out, gemini.Throttle(rpm=100))
    assert clock.slept == []  # no point waiting for tomorrow


def test_gives_up_after_max_tries(clock):
    def always_limited():
        raise rate_limit_error()

    with pytest.raises(gemini.GeminiQuotaError):
        gemini.call_with_retry(always_limited, gemini.Throttle(rpm=100), max_tries=2)


def test_overloaded_server_becomes_a_clean_error(clock):
    def overloaded():
        raise errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}})

    with pytest.raises(gemini.GeminiUnavailableError):
        gemini.call_with_retry(overloaded, gemini.Throttle(rpm=100), max_tries=2)


def test_bad_request_is_not_retried(clock):
    calls = []

    def bad():
        calls.append(1)
        raise errors.ClientError(400, {"error": {"code": 400, "message": "bad model name"}})

    with pytest.raises(errors.ClientError):
        gemini.call_with_retry(bad, gemini.Throttle(rpm=100))
    assert len(calls) == 1


# --- Cache ------------------------------------------------------------------


@pytest.fixture
def temp_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CACHE_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def test_cache_roundtrip(temp_cache):
    key = gemini.cache_key("embed", model="m", text="hello")
    assert gemini.cache_get(key) is None
    gemini.cache_put(key, [0.1, 0.2])
    assert gemini.cache_get(key) == [0.1, 0.2]


def test_cache_key_changes_with_model_and_text():
    a = gemini.cache_key("embed", model="m1", text="hello")
    assert a == gemini.cache_key("embed", model="m1", text="hello")
    assert a != gemini.cache_key("embed", model="m2", text="hello")
    assert a != gemini.cache_key("embed", model="m1", text="hello!")


def test_cache_off_when_dir_empty(monkeypatch):
    monkeypatch.setenv("CACHE_DIR", "")
    get_settings.cache_clear()
    key = gemini.cache_key("gen", prompt="x")
    gemini.cache_put(key, "y")  # silently does nothing
    assert gemini.cache_get(key) is None
    get_settings.cache_clear()


def test_daily_quota_message_names_the_quota_and_model(clock):
    body = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota", "details": [{
        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
        "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                        "quotaDimensions": {"model": "gemini-3.6-flash"}}]}]}}

    def out():
        raise errors.ClientError(429, body)

    with pytest.raises(gemini.GeminiQuotaError, match=r"PerDay.*\(gemini-3.6-flash\)"):
        gemini.call_with_retry(out, gemini.Throttle(rpm=100))
