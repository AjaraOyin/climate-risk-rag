"""Paths and helpers shared by the evaluation scripts."""

import csv
import io
import logging
import sys
from pathlib import Path

from app.config import utf8_console
from ingest.common import CHUNKS_FILE, read_jsonl

EVAL_DIR = Path(__file__).resolve().parent
CANDIDATES_FILE = EVAL_DIR / "candidates.csv"  # machine-drafted, not reviewed
GOLD_FILE = EVAL_DIR / "gold.csv"  # the 50 questions I checked by hand
RESULTS_DIR = EVAL_DIR / "results"

GOLD_COLUMNS = ("question", "expected_doc_id", "expected_page")


def setup() -> None:
    """Console and logging setup for the command-line scripts."""
    utf8_console()
    logging.basicConfig(level=logging.INFO, format="  %(asctime)s  %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpx2", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def output_prefix(gold_path: Path) -> str:
    """Results from anything but the reviewed gold file are marked as trials.

    Trial files are git-ignored, so numbers from unreviewed questions can't
    end up in the README by accident.
    """
    return "" if gold_path.resolve() == GOLD_FILE.resolve() else "trial_"


def read_csv(path: Path) -> list[dict]:
    """Read a CSV, including one saved by Excel on Windows."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="cp1252")
    # StringIO keeps line breaks that sit inside a quoted field intact.
    return list(csv.DictReader(io.StringIO(text, newline="")))


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    """utf-8-sig lets Excel show characters like the degree sign correctly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines) + "\n"


def indexed_pages() -> set[tuple[str, int]]:
    """Every (doc_id, page) that has at least one chunk."""
    return {(c["doc_id"], c["page"]) for c in read_jsonl(CHUNKS_FILE)}


def check_gold(rows: list[dict], pages: set[tuple[str, int]]) -> list[str]:
    """Return a list of problems, so a typo in gold.csv can't skew the scores."""
    problems = []
    seen = set()
    for number, row in enumerate(rows, start=2):  # row 1 of the file is the header
        missing = [c for c in GOLD_COLUMNS if not (row.get(c) or "").strip()]
        if missing:
            problems.append(f"row {number}: empty {', '.join(missing)}")
            continue
        question = row["question"].strip()
        if question.lower() in seen:
            problems.append(f"row {number}: duplicate question")
        seen.add(question.lower())
        try:
            page = int(row["expected_page"])
        except ValueError:
            problems.append(f"row {number}: page {row['expected_page']!r} is not a number")
            continue
        if (row["expected_doc_id"].strip(), page) not in pages:
            problems.append(f"row {number}: {row['expected_doc_id']} page {page} is not in the index")
    return problems


def load_gold(path: Path, limit: int | None = None) -> list[dict]:
    """Load and validate the questions; stop with a clear message if they're bad."""
    if not path.exists():
        sys.exit(f"{path} not found. Review eval/candidates.csv and save your 50 questions as eval/gold.csv.")
    rows = read_csv(path)
    problems = check_gold(rows, indexed_pages())
    if problems:
        sys.exit(f"Problems in {path.name}:\n  " + "\n  ".join(problems))
    if path.resolve() == GOLD_FILE.resolve() and len(rows) != 50:
        print(f"Note: gold.csv has {len(rows)} questions, not 50.")
    return rows[:limit] if limit else rows
