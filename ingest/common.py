"""Paths and helpers shared by the ingest scripts.

Everything under data/ is rebuilt from sources.yaml and is never committed.
"""

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

import yaml

ROOT = Path(__file__).resolve().parent.parent
SOURCES_FILE = ROOT / "ingest" / "sources.yaml"

DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"  # raw downloads: data/pdfs/<id>.pdf
PAGES_DIR = DATA_DIR / "pages"  # parsed text: data/pages/<id>.jsonl, one line per page
CHUNKS_FILE = DATA_DIR / "chunks.jsonl"  # final chunks, one per line


def load_sources() -> list[dict]:
    """Read sources.yaml and do a few sanity checks, so typos fail early."""
    with open(SOURCES_FILE, encoding="utf-8") as f:
        sources = yaml.safe_load(f)["sources"]

    ids = [s["id"] for s in sources]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"Duplicate ids in sources.yaml: {duplicates}")

    for s in sources:
        missing = {"id", "title", "publisher", "year", "hazard", "region", "url"} - s.keys()
        if missing:
            raise ValueError(f"{s.get('id', '?')} is missing {missing}")
        if s["hazard"] not in {"flood", "drought", "both"}:
            raise ValueError(f"{s['id']}: hazard must be flood, drought or both")
    return sources


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    """Write rows to a .jsonl file (one JSON object per line). Returns the count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


@contextmanager
def keep_awake():
    """Stop Windows from going to sleep while a long job runs.

    My first indexing run lost 2.5 hours because the laptop slept mid-run.
    SetThreadExecutionState tells Windows "this program is busy, don't idle
    to sleep" until we reset it. (Closing the lid can still force sleep.)
    Does nothing on macOS/Linux.
    """
    if sys.platform != "win32":
        yield
        return

    import ctypes

    es_continuous = 0x80000000
    es_system_required = 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous)  # back to normal


def read_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
