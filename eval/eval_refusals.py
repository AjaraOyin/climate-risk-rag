"""Check that the assistant refuses questions the reports can't answer.

The 50 gold questions are all answerable, so they never test the other half
of the job: saying "I don't have enough information" instead of making
something up. eval/refusals.csv holds 10 questions that have no answer in
the corpus: five off-topic ones and five on-topic ones the reports don't
cover. I checked each "not in the reports" question against the chunks
before adding it.

No judge is needed: a refusal is the exact NO_ANSWER text, so the check is
deterministic. There are two ways to end up refusing, and I report them
separately because they mean different things:

  refused   the model itself said it didn't know (the behaviour I want)
  blocked   the model answered without a valid citation, and the citation
            check replaced the answer (the safety net caught it)

Usage:
    python -m eval.eval_refusals
    python -m eval.eval_refusals --model gemini-3.5-flash-lite
"""

import argparse
import logging
import sys
from pathlib import Path

from app import gemini, rag
from app.config import get_settings
from eval.common import EVAL_DIR, RESULTS_DIR, markdown_table, read_csv, setup, write_csv

log = logging.getLogger(__name__)

REFUSALS_FILE = EVAL_DIR / "refusals.csv"
COLUMNS = ["category", "question", "why_unanswerable", "outcome", "answer", "citations", "model"]


def classify(result: dict) -> str:
    """refused, blocked or answered (see the module docstring)."""
    if result["answer"] != rag.NO_ANSWER:
        return "answered"
    return "refused" if result["grounded"] else "blocked"


def run_one(item: dict, model: str) -> dict:
    # No fallback model: every answer should come from the model being tested.
    result = rag.answer(item["question"], model=model)
    sources = "; ".join(f"{c['title']} p.{c['page']}" for c in result["citations"])
    return {**item, "outcome": classify(result), "answer": result["answer"], "citations": sources, "model": result["model"]}


def summarize(rows: list[dict]) -> list[tuple[str, str]]:
    total = len(rows)
    counts = {name: sum(r["outcome"] == name for r in rows) for name in ("refused", "blocked", "answered")}
    lines = [
        ("Questions", str(total)),
        ("Correctly declined (refused + blocked)", f"{counts['refused'] + counts['blocked']}/{total}"),
        ("Model refused by itself", f"{counts['refused']}/{total}"),
        ("Blocked by the citation check", f"{counts['blocked']}/{total}"),
        ("Answered anyway", f"{counts['answered']}/{total}"),
    ]
    for category in sorted({r["category"] for r in rows}):
        group = [r for r in rows if r["category"] == category]
        declined = sum(r["outcome"] != "answered" for r in group)
        lines.append((f"Declined, {category}", f"{declined}/{len(group)}"))
    return lines


def main() -> None:
    setup()
    parser = argparse.ArgumentParser(description="Check refusals on unanswerable questions.")
    parser.add_argument("--questions", type=Path, default=REFUSALS_FILE)
    parser.add_argument("--model", help="model that answers (default: GEN_MODEL)")
    args = parser.parse_args()

    model = args.model or get_settings().gen_model
    items = read_csv(args.questions)
    rows = []
    for number, item in enumerate(items, start=1):
        try:
            row = run_one(item, model)
        except gemini.GeminiUnavailableError as err:
            # Stop cleanly: a half-finished run would give misleading numbers.
            sys.exit(f"Stopped at question {number}/{len(items)}: {err}")
        log.info("%2d/%d  %-8s  %s", number, len(items), row["outcome"], item["question"][:70])
        rows.append(row)

    name = f"refusals_{model}"
    write_csv(RESULTS_DIR / f"{name}_by_question.csv", rows, COLUMNS)
    lines = summarize(rows)
    table = markdown_table(["Metric", "Result"], lines)
    detail = markdown_table(
        ["Category", "Question", "Outcome"],
        [[r["category"], r["question"], r["outcome"]] for r in rows],
    )
    report = f"# Refusal check ({model})\n\n{table}\n{detail}"
    (RESULTS_DIR / f"{name}.md").write_text(report, encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
