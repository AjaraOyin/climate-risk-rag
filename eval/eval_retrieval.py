"""Compare dense, sparse and hybrid retrieval on the gold questions.

    python -m eval.eval_retrieval
    python -m eval.eval_retrieval --gold eval/candidates.csv --limit 5   # trial run

Metrics, for each mode:
- Hit rate@5: how often the right source appears in the top 5.
- MRR: the average of 1/rank of the first right result in the top 10
  (1st place = 1, 2nd = 0.5, ... not found = 0).

Each is measured twice: "page" needs the exact expected page, "doc" only the
right report. The only API cost is embedding the questions, once, cached.
"""

import argparse
import sys
from pathlib import Path

from app import gemini
from app.config import get_settings
from app.search import MODES, get_qdrant, search
from eval.common import GOLD_FILE, RESULTS_DIR, load_gold, markdown_table, output_prefix, setup, write_csv
from ingest.common import CHUNKS_FILE, read_jsonl

HIT_K = 5
MRR_K = 10


def first_rank(hits: list, doc_id: str, page: int | None = None) -> int | None:
    """1-based rank of the first matching hit. page=None matches on the report only."""
    for rank, hit in enumerate(hits, start=1):
        if hit.doc_id == doc_id and (page is None or hit.page == page):
            return rank
    return None


def hit_rate(ranks: list[int | None], k: int = HIT_K) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def check_index_is_current() -> None:
    """Scores from a half-updated index would be misleading."""
    expected = sum(1 for _ in read_jsonl(CHUNKS_FILE))
    actual = get_qdrant().count(get_settings().qdrant_collection, exact=True).count
    if actual != expected:
        sys.exit(f"Qdrant has {actual} points but chunks.jsonl has {expected}. Finish ingest.index first.")


def main() -> None:
    setup()
    parser = argparse.ArgumentParser(description="Evaluate retrieval on the gold questions.")
    parser.add_argument("--gold", type=Path, default=GOLD_FILE)
    parser.add_argument("--limit", type=int, help="only use the first N questions")
    args = parser.parse_args()

    gold = load_gold(args.gold, args.limit)
    check_index_is_current()

    # Embed everything first with patient retries. search() then finds these
    # vectors in the cache and makes no further Gemini calls.
    questions = [row["question"].strip() for row in gold]
    try:
        gemini.embed(questions, task_type="RETRIEVAL_QUERY")
    except gemini.GeminiUnavailableError as err:
        sys.exit(f"Stopped: {err} Run this again later; finished questions are cached.")

    rows = []
    ranks: dict[tuple[str, str], list] = {(m, level): [] for m in MODES for level in ("page", "doc")}
    for item, question in zip(gold, questions):
        doc_id = item["expected_doc_id"].strip()
        page = int(item["expected_page"])
        row = {"question": question, "expected_doc_id": doc_id, "expected_page": page}
        for mode in MODES:
            hits = search(question, k=MRR_K, mode=mode)
            page_rank = first_rank(hits, doc_id, page)
            doc_rank = first_rank(hits, doc_id)
            ranks[mode, "page"].append(page_rank)
            ranks[mode, "doc"].append(doc_rank)
            row[f"{mode}_page_rank"] = page_rank or ""
            row[f"{mode}_doc_rank"] = doc_rank or ""
        rows.append(row)

    summary = []
    for mode in MODES:
        summary.append(
            {
                "mode": mode,
                "hit_rate_at_5_page": round(hit_rate(ranks[mode, "page"]), 3),
                "mrr_page": round(mrr(ranks[mode, "page"]), 3),
                "hit_rate_at_5_doc": round(hit_rate(ranks[mode, "doc"]), 3),
                "mrr_doc": round(mrr(ranks[mode, "doc"]), 3),
            }
        )

    prefix = output_prefix(args.gold)
    columns = ["question", "expected_doc_id", "expected_page"]
    columns += [f"{m}_{level}_rank" for m in MODES for level in ("page", "doc")]
    write_csv(RESULTS_DIR / f"{prefix}retrieval_by_question.csv", rows, columns)
    write_csv(RESULTS_DIR / f"{prefix}retrieval_summary.csv", summary, list(summary[0]))

    table = markdown_table(
        ["Search mode", "Hit rate@5 (page)", "MRR (page)", "Hit rate@5 (report)", "MRR (report)"],
        [list(s.values()) for s in summary],
    )
    note = f"\n{len(gold)} questions. One question moves a hit rate by {100 / len(gold):.1f} points.\n"
    (RESULTS_DIR / f"{prefix}retrieval.md").write_text(table + note, encoding="utf-8")
    print(table + note)
    print(f"Saved to eval/results/{prefix}retrieval*")


if __name__ == "__main__":
    main()
