"""Tests for the web app. The RAG pipeline is faked, so no API quota is used,
and each test gets its own throwaway SQLite database."""

import pytest
from fastapi.testclient import TestClient

from app import db, gemini, main
from app.config import get_settings
from ingest.common import load_sources

FAKE_RESULT = {
    "answer": "Floods affected 33 million people [1].",
    "citations": [{"number": 1, "title": "Pakistan PDNA", "publisher": "World Bank", "year": 2022, "page": 5,
                   "url": "https://x.org/r.pdf#page=5", "snippet": "33 million people"}],
    "grounded": True,
    "dropped_citations": [],
    "retrieved": ["pdna:p5:c0", "pdna:p6:c0"],
    "latency_ms": 1234,
    "model": "test-model",
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("ASKS_PER_IP_PER_HOUR", "3")
    monkeypatch.setenv("ASKS_PER_DAY", "100")
    get_settings.cache_clear()
    db.get_db.cache_clear()
    main.memory_limiter.hits.clear()

    calls = []

    def fake_answer(question, **kwargs):
        calls.append((question, kwargs))
        return FAKE_RESULT

    monkeypatch.setattr(main.rag, "answer", fake_answer)
    test_client = TestClient(main.app)
    test_client.calls = calls
    yield test_client
    get_settings.cache_clear()
    db.get_db.cache_clear()


def ask(client, question="How many people did the 2022 Pakistan floods affect?", ip="1.1.1.1", **filters):
    return client.post("/ask", json={"question": question, **filters}, headers={"x-real-ip": ip})


def test_home_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Climate Risk RAG" in response.text


def test_ask_returns_answer_and_question_id(client):
    data = ask(client, hazard="flood").json()
    assert data["answer"].startswith("Floods affected")
    assert data["citations"][0]["page"] == 5
    assert data["cached"] is False and isinstance(data["question_id"], int)
    assert client.calls[0][1]["hazard"] == "flood"
    assert client.calls[0][1]["max_tries"] == 2  # short retries for visitors


def test_repeated_question_comes_from_the_cache(client):
    ask(client, "What is SPI?")
    second = ask(client, "  what is   SPI? ").json()  # same question, different case and spacing
    assert second["cached"] is True
    assert len(client.calls) == 1  # the pipeline ran once


def test_different_filters_are_not_the_same_cache_entry(client):
    ask(client, "What is SPI?")
    ask(client, "What is SPI?", region="global")
    assert len(client.calls) == 2


def test_rate_limit_per_ip(client):
    for n in range(3):
        assert ask(client, f"Question number {n}?").status_code == 200
    blocked = ask(client, "One question too many?")
    assert blocked.status_code == 429
    assert "try again" in blocked.json()["error"]
    assert ask(client, "Someone else asking?", ip="2.2.2.2").status_code == 200


def test_cache_hits_do_not_count_toward_the_limit(client):
    for _ in range(5):
        assert ask(client, "What is SPI?").status_code == 200


def test_daily_quota_gives_a_friendly_message(client, monkeypatch):
    def out_of_quota(question, **kwargs):
        raise gemini.GeminiQuotaError("Daily Gemini quota used up: GenerateRequestsPerDay... Try again tomorrow.")

    monkeypatch.setattr(main.rag, "answer", out_of_quota)
    response = ask(client)
    assert response.status_code == 503
    assert response.json() == {"error": main.QUOTA_GONE}


def test_busy_model_gives_a_friendly_message(client, monkeypatch):
    def busy(question, **kwargs):
        raise gemini.GeminiUnavailableError("Gemini is unavailable right now (HTTP 503).")

    monkeypatch.setattr(main.rag, "answer", busy)
    assert ask(client).json() == {"error": main.BUSY}


def test_unexpected_error_shows_no_stack_trace(client, monkeypatch):
    def broken(question, **kwargs):
        raise ValueError("secret internal detail")

    monkeypatch.setattr(main.rag, "answer", broken)
    response = ask(client)
    assert response.status_code == 500
    assert "secret" not in response.text


@pytest.mark.parametrize("payload", [{"question": "hi"}, {"question": "x" * 501}, {"question": "Floods?", "region": "mars"},
                                     {"question": "Floods?", "hazard": "fire"}])
def test_bad_input_is_rejected_with_a_short_message(client, payload):
    response = client.post("/ask", json=payload)
    assert response.status_code == 422
    assert list(response.json()) == ["error"]


def test_feedback_is_saved(client):
    qid = ask(client).json()["question_id"]
    assert client.post("/feedback", json={"question_id": qid, "rating": "up"}).json() == {"ok": True}
    assert client.post("/feedback", json={"question_id": 99999, "rating": "up"}).status_code == 404


def test_stats_page_counts_and_escapes(client):
    ask(client, "<script>alert(1)</script> floods?")
    qid = ask(client, "Another question?").json()["question_id"]
    client.post("/feedback", json={"question_id": qid, "rating": "down"})
    page = client.get("/stats").text
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page
    assert "Questions asked" in page and "0% (0 up, 1 down)" in page


def test_chat_still_works_when_the_database_is_down(client, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite:///no/such/folder/app.db")
    get_settings.cache_clear()
    db.get_db.cache_clear()
    response = ask(client)
    assert response.status_code == 200
    assert response.json()["question_id"] is None  # nothing logged, but the visitor got an answer


def test_client_ip_prefers_trusted_headers():
    class FakeRequest:
        def __init__(self, headers):
            self.headers = headers
            self.client = None

    assert main.client_ip(FakeRequest({"x-real-ip": "9.9.9.9", "x-forwarded-for": "1.1.1.1"})) == "9.9.9.9"
    # On Render the proxy appends the real IP last; earlier entries can be faked.
    assert main.client_ip(FakeRequest({"x-forwarded-for": "6.6.6.6, 5.5.5.5"})) == "5.5.5.5"
    assert main.client_ip(FakeRequest({})) == "unknown"


def test_region_list_matches_sources_yaml():
    assert set(main.REGIONS) == {s["region"] for s in load_sources()}


def test_ip_is_never_stored_raw(client):
    ask(client, ip="203.0.113.7")
    row = db.get_db().run("SELECT ip_hash FROM questions", fetch="one")
    assert "203.0.113.7" not in row[0] and len(row[0]) == 16
