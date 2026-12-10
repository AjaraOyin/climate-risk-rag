"""Offline tests for the evaluation logic (no API calls)."""

import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import common, eval_answers, eval_retrieval, make_questions

# --- retrieval metrics --------------------------------------------------------


def hit(doc: str, page: int):
    return SimpleNamespace(doc_id=doc, page=page)


def test_first_rank_by_page_and_by_report():
    hits = [hit("a", 1), hit("b", 2), hit("b", 7)]
    assert eval_retrieval.first_rank(hits, "b", 7) == 3
    assert eval_retrieval.first_rank(hits, "b") == 2
    assert eval_retrieval.first_rank(hits, "c") is None


def test_hit_rate_counts_only_the_top_k():
    assert eval_retrieval.hit_rate([1, 5, 6, None], k=5) == 0.5


def test_mrr():
    assert eval_retrieval.mrr([1, 2, None, 4]) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)


# --- gold file checks ---------------------------------------------------------


def gold_row(question="Q?", doc="a", page="1"):
    return {"question": question, "expected_doc_id": doc, "expected_page": page}


def test_valid_gold_has_no_problems():
    assert common.check_gold([gold_row()], {("a", 1)}) == []


def test_gold_problems_are_reported_with_row_numbers():
    rows = [gold_row(), gold_row(), gold_row("Other?", "a", "x"), gold_row("New?", "a", "9"), gold_row("", "a", "1")]
    problems = common.check_gold(rows, {("a", 1)})
    assert any("row 3" in p and "duplicate" in p for p in problems)
    assert any("row 4" in p and "not a number" in p for p in problems)
    assert any("row 5" in p and "not in the index" in p for p in problems)
    assert any("row 6" in p and "question" in p for p in problems)


def test_only_the_real_gold_file_counts_as_official():
    assert common.output_prefix(common.GOLD_FILE) == ""
    assert common.output_prefix(Path("eval/candidates.csv")) == "trial_"


def test_csv_round_trip_keeps_special_characters(tmp_path):
    path = tmp_path / "x.csv"
    common.write_csv(path, [{"question": "Warming of 1.5°C, really?"}], ["question"])
    assert common.read_csv(path) == [{"question": "Warming of 1.5°C, really?"}]


# --- question drafting --------------------------------------------------------


def test_allocation_gives_everyone_the_minimum_and_favours_big_reports():
    shares = make_questions.allocate({"big": 100, "mid": 20, "tiny": 1}, total=12)
    assert shares["tiny"] == 1  # can't exceed its pages
    assert shares["mid"] >= 2
    assert shares["big"] > shares["mid"]
    assert sum(shares.values()) == 12


def test_allocation_stops_when_documents_run_out():
    assert sum(make_questions.allocate({"a": 2, "b": 1}, total=10).values()) == 3


def test_one_chunk_per_page():
    chunks = [{"page": 1}, {"page": 1}, {"page": 2}]
    assert sorted(c["page"] for c in make_questions.one_chunk_per_page(chunks, random.Random(1))) == [1, 2]


def test_table_like_chunks_are_skipped():
    prose = {"text": "Floods affect river communities across the region every year. " * 12}
    table = {"text": "12.5 33.1 48.9 71.2 90.4 " * 30}
    assert make_questions.is_eligible(prose)
    assert not make_questions.is_eligible(table)


def test_parse_draft_handles_null_and_bad_json():
    assert make_questions.parse_draft('{"question": null}') is None
    assert make_questions.parse_draft("not json") is None
    assert make_questions.parse_draft('{"question": "Why?", "answer": "A", "evidence": "B"}')["question"] == "Why?"


def test_review_flags():
    chunk = {"doc_id": "d", "page": 3, "title": "T", "id": "d:p3:c0", "text": "Floods displaced 8 million people in 2022."}
    good = make_questions.to_row({"question": "How many people did floods displace in 2022?", "answer": "8 million",
                                  "evidence": "displaced 8 million people"}, chunk)
    assert good["evidence_found"] == "yes" and good["wording_warning"] == ""
    bad = make_questions.to_row({"question": "What does the report say?", "answer": "", "evidence": "made up"}, chunk)
    assert bad["evidence_found"] == "NO" and bad["wording_warning"] == "check"


# --- answer judging -----------------------------------------------------------


def test_parse_verdicts_matches_items_by_number():
    reply = json.dumps({"verdicts": [
        {"item": 2, "relevance": "relevant", "faithful": "partly", "reason": "One claim is unsupported."},
        {"item": 1, "relevance": "relevant", "faithful": "yes", "reason": "ok"},
    ]})
    verdicts = eval_answers.parse_verdicts(reply, 2)
    assert [v["faithful"] for v in verdicts] == ["yes", "partly"]


def test_one_bad_verdict_does_not_spoil_the_batch():
    reply = json.dumps({"verdicts": [
        {"item": 1, "relevance": "great", "faithful": "yes"},  # unknown label
        {"item": 2, "relevance": "relevant", "faithful": "no", "reason": "x"},
        {"item": 9, "relevance": "relevant", "faithful": "yes"},  # no such item
    ]})
    verdicts = eval_answers.parse_verdicts(reply, 3)
    assert verdicts[0] is None and verdicts[1]["faithful"] == "no" and verdicts[2] is None


def test_unreadable_judge_reply():
    assert eval_answers.parse_verdicts("oops", 2) == [None, None]


def test_judge_prompt_numbers_items():
    items = [{"question": f"Q{i}?", "answer": "A [1].", "context": [{"number": 1, "text": "T"}]} for i in (1, 2)]
    prompt = eval_answers.judge_prompt(items)
    lines = prompt.splitlines()
    assert lines[:3] == ["=== Item 1 ===", "Question:", "Q1?"]
    assert "=== Item 2 ===" in lines and "=== Item 3 ===" not in lines


def test_page_match_does_not_confuse_page_1_with_page_19():
    assert eval_answers.page_was_retrieved(["doc:p19:c0"], "doc", 19)
    assert not eval_answers.page_was_retrieved(["doc:p19:c0"], "doc", 1)


def fake_answer(citations=True, grounded=True):
    return {
        "answer": "Floods rose [1]." if citations else "No information.",
        "citations": [{"title": "Report", "page": 4}] if citations else [],
        "context": [{"number": 1, "text": "Floods rose."}] if citations else [],
        "grounded": grounded,
        "dropped_citations": [],
        "retrieved": ["d:p4:c0"],
    }


def test_refusals_need_no_judge(monkeypatch):
    monkeypatch.setattr(eval_answers.rag, "answer", lambda *a, **k: fake_answer(citations=False))
    row, judge_input = eval_answers.answer_row(gold_row("Q?", "d", "4"))
    assert row["outcome"] == "refused" and judge_input is None
    assert row["expected_page_retrieved"] == "yes"


def test_cited_answer_goes_to_the_judge(monkeypatch):
    monkeypatch.setattr(eval_answers.rag, "answer", lambda *a, **k: fake_answer())
    row, judge_input = eval_answers.answer_row(gold_row("Q?", "d", "9"))
    assert row["outcome"] == "pending"
    assert judge_input["context"][0]["text"] == "Floods rose."
    assert row["expected_page_retrieved"] == "no"



def test_summary_percentages_use_judged_answers():
    rows = [
        {"outcome": "answered", "relevance": "relevant", "faithful": "yes", "invented_citations": 0},
        {"outcome": "answered", "relevance": "not_relevant", "faithful": "no", "invented_citations": 1},
        {"outcome": "refused", "relevance": "", "faithful": "", "invented_citations": 0},
    ]
    summary = dict(eval_answers.summarize(rows, total_questions=4))
    assert summary["Questions graded"] == "3 of 4"
    assert summary["Relevant (of judged)"] == "1 (50%)"
    assert summary["Refused (not enough information)"] == "1 (33%)"


def test_evenly_spaced_sample_spreads_across_the_file():
    rows = list(range(50))
    assert eval_answers.evenly_spaced(rows, 10) == [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
    assert eval_answers.evenly_spaced(rows[:3], 10) == [0, 1, 2]


# --- refusal check -------------------------------------------------------------

from app import rag  # noqa: E402
from eval import eval_refusals  # noqa: E402


def test_classify_refusal_outcomes():
    assert eval_refusals.classify({"answer": rag.NO_ANSWER, "grounded": True}) == "refused"
    assert eval_refusals.classify({"answer": rag.NO_ANSWER, "grounded": False}) == "blocked"
    assert eval_refusals.classify({"answer": "France won [1].", "grounded": True}) == "answered"


def test_refusal_summary_counts_by_category():
    rows = [
        {"category": "off-topic", "outcome": "refused"},
        {"category": "off-topic", "outcome": "blocked"},
        {"category": "not-in-reports", "outcome": "answered"},
        {"category": "not-in-reports", "outcome": "refused"},
    ]
    lines = dict(eval_refusals.summarize(rows))
    assert lines["Correctly declined (refused + blocked)"] == "3/4"
    assert lines["Answered anyway"] == "1/4"
    assert lines["Declined, off-topic"] == "2/2"
    assert lines["Declined, not-in-reports"] == "1/2"


def test_refusal_questions_file_is_well_formed():
    rows = eval_refusals.read_csv(eval_refusals.REFUSALS_FILE)
    assert len(rows) == 10
    assert {r["category"] for r in rows} == {"off-topic", "not-in-reports"}
    assert all(r["question"].strip() and r["why_unanswerable"].strip() for r in rows)
