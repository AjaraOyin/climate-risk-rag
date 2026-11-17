"""Tests for the text cleaning and chunking rules (no PDFs needed)."""

from app.gemini import estimate_tokens
from ingest import chunk
from ingest.parse import (
    clean,
    looks_like_references,
    parse_page_ranges,
    rejoin_split_words,
    strip_running_headers,
)

# --- parse.py ---------------------------------------------------------------


def test_clean_joins_hyphenated_words_and_drops_dot_leaders():
    raw = "Changes in precipi-\ntation extremes\nA: Introduction \ufffd\ufffd\ufffd\ufffd\ufffd\ufffd 4\nB: Impacts ........ 9"
    text = clean(raw)
    assert "precipitation" in text
    assert "\ufffd" not in text
    assert "...." not in text


def test_clean_keeps_real_hyphens():
    # Capital letter after the break: probably a real hyphen, so leave it alone.
    assert clean("flood-\nRelated") == "flood-\nRelated"


SURNAMES = ["Seneviratne", "Nicholls", "Easterling", "Kundzewicz", "Handmer", "Douville", "O'Neill", "Dunn",
            "Donat", "Trenberth", "Sheffield", "Spinoni", "Vicente-Serrano", "Hirabayashi", "Arnell"]


def test_reference_page_is_detected():
    entries = [f"{name}, S.I., and N. Smith, 2019: A study of floods. J. Hydrol., 12, 1-10." for name in SURNAMES]
    assert looks_like_references("\n".join(entries))


def test_citation_heavy_body_text_is_kept():
    # IPCC body text: lots of "(X et al., 2016)" but no bibliography entries.
    body = " ".join(
        f"Heavy precipitation has increased over most land regions (Donat et al., 20{10 + i}; Dunn et al., 2020)."
        for i in range(30)
    )
    assert not looks_like_references(body)


def test_split_words_are_rejoined():
    pages = ["Drought is associ -\nated with heat.", "It is associated with losses.", "An inde -\nterminate risk."]
    fixed = rejoin_split_words(pages)
    assert "associated with heat" in fixed[0]  # joined word exists elsewhere
    assert "indeterminate risk" in fixed[2]  # "inde" is not a word on its own


def test_real_dash_at_line_end_is_kept():
    pages = ["Forests rejuvenate -\nwater flows return.", "Soils rejuvenate slowly."]
    fixed = rejoin_split_words(pages)
    assert "rejuvenatewater" not in fixed[0]


def test_page_ranges():
    assert parse_page_ranges("1-3,7") == {1, 2, 3, 7}
    assert parse_page_ranges(None) is None


def test_running_headers_are_removed_but_body_kept():
    topics = ["river floods", "flash floods", "meteorological drought", "soil moisture", "groundwater", "storm surge"]
    pages = [
        f"{1690 + i} Chapter 11 Weather and Climate Extremes\n"
        f"This page discusses {topic}.\nIt has several lines.\nAbout {topic} trends.\nAnd {topic} projections."
        for i, topic in enumerate(topics)
    ]
    cleaned = strip_running_headers(pages)
    assert all("Chapter 11" not in p for p in cleaned)
    assert "This page discusses groundwater." in cleaned[4]


# --- chunk.py ---------------------------------------------------------------


def make_page(n_sentences: int) -> str:
    return " ".join(f"Sentence number {i} says something about drought risk in the region." for i in range(n_sentences))


def test_chunks_stay_near_target_size():
    pieces = chunk.chunk_page(make_page(200))
    assert len(pieces) > 1
    for p in pieces:
        # Target, plus at most one carried-over overlap and one more sentence.
        assert estimate_tokens(p) <= chunk.TARGET_TOKENS + chunk.MAX_OVERLAP_SENTENCE


def test_consecutive_chunks_overlap():
    first, second = chunk.chunk_page(make_page(200))[:2]
    # The second chunk opens with sentences carried over from the end of the first.
    opening = second.split(". ")[0] + "."
    assert opening in first[-400:]  # it appears near the end of the first chunk


def test_small_leftover_is_merged():
    # Just over one chunk's worth: the tiny remainder should not be its own chunk.
    pieces = chunk.chunk_page(make_page(26))
    assert all(estimate_tokens(p) >= chunk.MIN_TOKENS for p in pieces)


def test_giant_sentence_is_split():
    table_row = " ".join(["1.5°C"] * 2000)  # no full stops, like a table
    pieces = chunk.split_sentences(table_row)
    assert len(pieces) > 1
    assert all(estimate_tokens(p) <= chunk.TARGET_TOKENS for p in pieces)


def test_short_page_gives_one_chunk():
    assert len(chunk.chunk_page("Floods displaced 8 million people in 2022.")) == 1
