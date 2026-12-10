"""Tests for the citation checker and the answer pipeline (no API calls).

Search and generation are replaced by fakes, so these run offline.
"""

import pytest

from app import rag
from app.search import Hit

# --- check_citations ----------------------------------------------------------


def test_valid_citations_are_kept():
    text, used, dropped = rag.check_citations("Droughts are increasing [1]. Floods too [2].", k=5)
    assert text == "Droughts are increasing [1]. Floods too [2]."
    assert used == [1, 2]
    assert dropped == []


def test_out_of_range_citation_is_removed():
    text, used, dropped = rag.check_citations("Losses were $30 billion [7].", k=5)
    assert text == "Losses were $30 billion."
    assert used == []
    assert dropped == [7]


def test_mixed_group_keeps_only_valid_numbers():
    text, used, dropped = rag.check_citations("Rain extremes rise [1, 7, 3].", k=5)
    assert text == "Rain extremes rise [1, 3]."
    assert used == [1, 3]
    assert dropped == [7]


def test_zero_is_invalid():
    _, used, dropped = rag.check_citations("Claim [0].", k=5)
    assert used == [] and dropped == [0]


def test_ranges_and_adjacent_brackets():
    text, used, _ = rag.check_citations("See [2-4] and [5][1].", k=5)
    assert used == [2, 3, 4, 5, 1]
    assert "[2, 3, 4]" in text


def test_source_prefix_variant():
    text, used, _ = rag.check_citations("Per the report [Source 2].", k=5)
    assert used == [2]
    assert text == "Per the report [2]."


def test_used_numbers_are_unique_in_first_use_order():
    _, used, _ = rag.check_citations("A [3]. B [1]. C [3].", k=5)
    assert used == [3, 1]


def test_square_brackets_that_are_not_citations_are_left_alone():
    text, used, _ = rag.check_citations("Warming of [about] 1.5°C [1].", k=5)
    assert "[about]" in text
    assert used == [1]


def test_refusal_detection():
    assert rag.is_refusal(rag.NO_ANSWER)
    assert rag.is_refusal("Sorry, I do not have enough information to say.")
    assert not rag.is_refusal("Floods displaced 8 million people [1].")


# --- build_prompt / snippet ---------------------------------------------------


def make_hit(i: int, text: str = "Some text about floods.") -> Hit:
    return Hit(
        chunk_id=f"doc:p{i}:c0", doc_id="doc", title="Flood Report", publisher="WMO", year=2024,
        page=i, url="https://x.org/r.pdf", hazard="flood", region="global", text=text, score=0.5,
    )


def test_prompt_numbers_chunks_from_one():
    prompt = rag.build_prompt("Why?", [make_hit(10), make_hit(20)])
    assert "[1] Flood Report (WMO, 2024), page 10" in prompt
    assert "[2] Flood Report (WMO, 2024), page 20" in prompt
    assert "[3]" not in prompt


def test_chunks_from_same_page_are_merged_in_reading_order():
    a = make_hit(19, "second part")
    a.chunk_id = "doc:p19:c1"
    b = make_hit(7, "other page")
    c = make_hit(19, "first part")
    c.chunk_id = "doc:p19:c0"
    merged = rag.merge_same_page([a, b, c])
    assert [h.page for h in merged] == [19, 7]  # page 19 keeps its best rank
    assert merged[0].text == "first part\n...\nsecond part"


def test_snippet_cuts_at_word_boundary():
    snippet = rag.make_snippet("word " * 200)
    assert len(snippet) <= rag.SNIPPET_CHARS + 3
    assert snippet.endswith("word...")


# --- answer() with fake search and generation -------------------------------


@pytest.fixture
def fake_pipeline(monkeypatch):
    """Replace search and Gemini with fakes; the test sets what the 'model' says."""
    hits = [make_hit(5, "Floods in 2022 affected 33 million people."), make_hit(9, "Damage reached $14.9 billion.")]
    state = {"reply": "", "calls": 0}

    def fake_generate(prompt, **kwargs):
        state["calls"] += 1
        return state["reply"]

    monkeypatch.setattr(rag, "search", lambda question, **kw: hits)
    monkeypatch.setattr(rag.gemini, "generate", fake_generate)
    return state


def test_answer_returns_checked_citations(fake_pipeline):
    fake_pipeline["reply"] = "33 million people were affected [1] and damage hit $14.9 billion [2, 6]."
    result = rag.answer("How bad were the floods?")
    assert result["grounded"] is True
    assert result["answer"] == "33 million people were affected [1] and damage hit $14.9 billion [2]."
    assert [c["number"] for c in result["citations"]] == [1, 2]
    assert result["citations"][0]["page"] == 5
    assert result["citations"][0]["url"].endswith("#page=5")
    assert result["dropped_citations"] == [6]


def test_uncited_answer_is_replaced(fake_pipeline):
    fake_pipeline["reply"] = "Floods were very bad."  # no citations at all
    result = rag.answer("How bad were the floods?")
    assert result["answer"] == rag.NO_ANSWER
    assert result["grounded"] is False
    assert result["citations"] == []


def test_answer_with_only_invented_citations_is_replaced(fake_pipeline):
    fake_pipeline["reply"] = "Floods were very bad [8]."
    result = rag.answer("How bad were the floods?")
    assert result["answer"] == rag.NO_ANSWER
    assert result["dropped_citations"] == [8]


def test_refusal_passes_through(fake_pipeline):
    fake_pipeline["reply"] = rag.NO_ANSWER
    result = rag.answer("Who won the World Cup?")
    assert result["answer"] == rag.NO_ANSWER
    assert result["grounded"] is True  # refusing is the correct, grounded behaviour
    assert result["citations"] == []


def test_no_hits_skips_the_model(monkeypatch):
    calls = []
    monkeypatch.setattr(rag, "search", lambda question, **kw: [])
    monkeypatch.setattr(rag.gemini, "generate", lambda *a, **kw: calls.append(1))
    result = rag.answer("Floods in Antarctica?", region="antarctica")
    assert result["answer"] == rag.NO_ANSWER
    assert calls == []  # no quota spent


# --- fallback model ----------------------------------------------------------


def busy_model(down: set[str], models_called: list[str]):
    """A fake generate() where the models in `down` are overloaded."""

    def fake_generate(prompt, model=None, **kwargs):
        models_called.append(model)
        if model in down:
            raise rag.gemini.GeminiUnavailableError("Gemini is unavailable right now (HTTP 503).")
        return "33 million people were affected [1]."

    return fake_generate


def test_fallback_used_when_main_model_is_down(monkeypatch):
    called = []
    monkeypatch.setattr(rag, "search", lambda question, **kw: [make_hit(5, "33 million affected.")])
    monkeypatch.setattr(rag.gemini, "generate", busy_model({"main"}, called))
    result = rag.answer("How bad were the floods?", model="main", fallback="spare")
    assert called == ["main", "spare"]
    assert result["model"] == "spare"  # the logs show which model really answered
    assert result["grounded"] is True


def test_fallback_not_tried_when_main_model_works(monkeypatch):
    called = []
    monkeypatch.setattr(rag, "search", lambda question, **kw: [make_hit(5, "33 million affected.")])
    monkeypatch.setattr(rag.gemini, "generate", busy_model(set(), called))
    result = rag.answer("How bad were the floods?", model="main", fallback="spare")
    assert called == ["main"]
    assert result["model"] == "main"


def test_no_fallback_means_the_error_is_raised(monkeypatch):
    called = []
    monkeypatch.setattr(rag, "search", lambda question, **kw: [make_hit(5, "33 million affected.")])
    monkeypatch.setattr(rag.gemini, "generate", busy_model({"main"}, called))
    with pytest.raises(rag.gemini.GeminiUnavailableError):
        rag.answer("How bad were the floods?", model="main")
    assert called == ["main"]


def test_both_models_down_raises(monkeypatch):
    called = []
    monkeypatch.setattr(rag, "search", lambda question, **kw: [make_hit(5, "33 million affected.")])
    monkeypatch.setattr(rag.gemini, "generate", busy_model({"main", "spare"}, called))
    with pytest.raises(rag.gemini.GeminiUnavailableError):
        rag.answer("How bad were the floods?", model="main", fallback="spare")
    assert called == ["main", "spare"]


# --- snippets that match the claim ---------------------------------------------

FOOTNOTE_PAGE = (
    "Introduction 21 Eckstein, David, Vera Kunzel, and Laura Schafer. 2021. Global Climate Risk Index 2021. "
    "Germanwatch Briefing Paper. https://www.germanwatch.org/en/19777. 22 ND-GAIN Index (dataset). "
    "23 Government of Pakistan. 2022. Revised Floods Response Plan. https://example.org/plan.pdf. "
    "The disaster was triggered by the heaviest monsoon rains ever recorded in the country. "
    "Around 33 million people, one in seven, have been affected, including nearly 8 million displaced. "
    "Schools and clinics in Sindh were closed for months while the water receded slowly."
)


def test_claims_citing_picks_the_right_sentences():
    text = "33 million were affected [1, 2]. Damage reached $14.9 billion [2]. Schools closed [3]."
    assert rag.claims_citing(text, 1) == "33 million were affected [1, 2]."
    assert rag.claims_citing(text, 2) == "33 million were affected [1, 2]. Damage reached $14.9 billion [2]."
    assert rag.claims_citing(text, 4) == ""


def test_snippet_skips_footnotes_and_shows_the_supporting_text():
    snippet = rag.make_snippet(FOOTNOTE_PAGE, claim="The floods affected 33 million people and displaced 8 million [1].")
    assert "33 million people" in snippet
    assert "Eckstein" not in snippet and "http" not in snippet
    assert len(snippet) <= rag.SNIPPET_CHARS + 6  # plus the "..." on each side


def test_snippet_without_matching_words_falls_back_to_the_start():
    snippet = rag.make_snippet(FOOTNOTE_PAGE, claim="Glaciers in Peru [1].")
    assert snippet.startswith("Introduction 21")


def test_answer_snippets_follow_the_claims(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda question, **kw: [make_hit(5, FOOTNOTE_PAGE)])
    monkeypatch.setattr(rag.gemini, "generate", lambda *a, **kw: "About 33 million people were affected [1].")
    result = rag.answer("How many people were affected?")
    assert "33 million people" in result["citations"][0]["snippet"]
