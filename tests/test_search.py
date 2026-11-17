"""Offline tests for search helpers (no Qdrant or Gemini calls)."""

import pytest

from app import search


def test_no_filters_means_no_filter():
    assert search.build_filter() is None


def test_hazard_filter_also_matches_both():
    flt = search.build_filter(hazard="flood")
    cond = flt.must[0]
    assert cond.key == "hazard"
    assert set(cond.match.any) == {"flood", "both"}


def test_year_range_and_region_combine():
    flt = search.build_filter(region="south-asia", year_from=2020, year_to=2023)
    keys = {c.key for c in flt.must}
    assert keys == {"region", "year"}
    year = next(c for c in flt.must if c.key == "year")
    assert (year.range.gte, year.range.lte) == (2020, 2023)


def test_open_ended_year_range():
    year = search.build_filter(year_from=2021).must[0]
    assert year.range.gte == 2021 and year.range.lte is None


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        search.search("floods", mode="bm25")


def test_hit_link_jumps_to_page():
    hit = search.Hit("d:p5:c0", "d", "T", "P", 2022, 5, "https://x.org/a.pdf", "flood", "global", "text", 0.1)
    assert hit.link == "https://x.org/a.pdf#page=5"
