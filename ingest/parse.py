"""Turn each PDF into clean text, one record per page.

    python -m ingest.parse

Output: data/pages/<id>.jsonl with {"doc_id", "page", "text"} per line.

"page" is the PDF's own page index starting at 1 (not the number printed in
the report's footer). That way a citation can link straight to url#page=N.
"""

import logging
import re
import time

import pypdf
from pypdf import PdfReader

from ingest.common import PAGES_DIR, PDF_DIR, load_sources, write_jsonl

# pypdf warns about every odd font it meets; the text still comes out fine.
logging.getLogger("pypdf").setLevel(logging.ERROR)

# pypdf stops parsing a page after 2 million content-stream tokens, to protect
# against malicious PDFs. Some pages here (big tables in IPCC SREX ch. 3, maps
# in the ESOTC) are legitimately larger, and my first run silently lost 14 of
# them. These PDFs come from trusted publishers, so I raise the limit 10x.
pypdf.overwrite_configuration(stream_parsing_work_maximum_count=20_000_000)

# A word split across lines with a spaced hyphen: "associ -\nated". The UNDRR
# drought report does this ~1,000 times; it breaks keyword search on that report.
SPLIT_WORD = re.compile(r"\b([A-Za-z]+) - ?\n([a-z]+)\b")

MIN_WORDS = 40  # pages shorter than this are covers, blank pages or full-page images

# A bibliography entry looks like "Seneviratne, S.I., " - surname, comma,
# initials. Body text cites as "(Seneviratne et al., 2012)", which doesn't match.
AUTHOR_ENTRY = re.compile(r"\b[A-Z][A-Za-z'\-]+, (?:[A-Z]\.[ -]?){1,3}")
DOI = re.compile(r"doi[:.]|doi\.org", re.IGNORECASE)


def clean(text: str) -> str:
    """Tidy up typical PDF-extraction mess without changing the meaning."""
    text = text.replace("\u00ad", "")  # invisible soft hyphens
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl")  # ligatures
    # Table-of-contents dot leaders ("Introduction ......... 5") come out as
    # runs of dots or of the "unknown character" symbol (\ufffd). Drop them.
    text = re.sub(r"(?:[\ufffd.][ ]?){4,}", " ", text)
    text = text.replace("\ufffd", "")
    # Re-join words broken across lines: "precipi-\ntation" -> "precipitation".
    # Only when a lowercase letter follows, so "flood-\nRelated" stays as is.
    text = re.sub(r"(\w)-\n(?=[a-z])", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)  # runs of spaces -> one space
    text = re.sub(r"\n\s*\n+", "\n\n", text)  # keep paragraph breaks, drop blank runs
    return text.strip()


def looks_like_references(text: str) -> bool:
    """True for bibliography pages.

    Keeping them would flood keyword search with author names and journal
    titles. (My first version counted years like "2016;" instead, but IPCC
    body text is so citation-heavy that it threw away real content pages.)
    """
    return len(AUTHOR_ENTRY.findall(text)) >= 12 or len(DOI.findall(text)) >= 6


def _line_key(line: str) -> str:
    """Normalise a line so "1694 Chapter 11" and "1695 Chapter 11" match."""
    return re.sub(r"\d+", "#", line.strip().lower())


def strip_running_headers(texts: list[str], edge: int = 3, share: float = 0.3) -> list[str]:
    """Remove page headers/footers that repeat on many pages of a document.

    I only look at the first and last `edge` lines of each page (where headers
    and footers live) and drop a line if it shows up on at least `share` of
    the pages. Short documents are left alone: too few pages to tell.
    """
    if len(texts) < 5:
        return texts

    counts: dict[str, int] = {}
    for text in texts:
        lines = text.splitlines()
        for key in {_line_key(l) for l in lines[:edge] + lines[-edge:] if l.strip()}:
            counts[key] = counts.get(key, 0) + 1
    repeated = {k for k, n in counts.items() if n >= share * len(texts)}

    cleaned = []
    for text in texts:
        lines = text.splitlines()
        keep = [
            line
            for i, line in enumerate(lines)
            # only strip at the edges, never in the middle of the page
            if not ((i < edge or i >= len(lines) - edge) and _line_key(line) in repeated)
        ]
        cleaned.append("\n".join(keep).strip())
    return cleaned


def rejoin_split_words(texts: list[str]) -> list[str]:
    """Fix "associ -\nated" -> "associated" across one document's pages.

    The catch: a real dash can also sit at the end of a line ("rejuvenate -\n
    water"). So I build the document's own vocabulary (leaving out the split
    pieces themselves) and join only when it looks like one word:
      - the joined word appears elsewhere in the document, or
      - the first piece is not a word on its own ("inde" + "terminate").
    """
    vocab = set()
    for text in texts:
        without_splits = SPLIT_WORD.sub(" ", text)
        vocab.update(w.lower() for w in re.findall(r"[A-Za-z]+", without_splits))

    def fix(match: re.Match) -> str:
        first, second = match.group(1), match.group(2)
        joined = first + second
        if joined.lower() in vocab or first.lower() not in vocab:
            return joined
        return match.group(0)  # a real dash at the end of a line: leave it

    return [SPLIT_WORD.sub(fix, text) for text in texts]


def parse_page_ranges(spec: str | None) -> set[int] | None:
    """Turn "13-36,121-302" into a set of page numbers. None means all pages."""
    if not spec:
        return None
    pages = set()
    for part in str(spec).split(","):
        start, _, end = part.strip().partition("-")
        pages.update(range(int(start), int(end or start) + 1))
    return pages


def parse_pdf(doc_id: str, only_pages: set[int] | None = None) -> tuple[list[dict], int, int, list[int]]:
    """Return (kept pages, pages in the PDF, pages skipped as references, pages that failed)."""
    reader = PdfReader(PDF_DIR / f"{doc_id}.pdf")

    # First pass: extract raw text for every page I want.
    numbers, texts, failed = [], [], []
    for number, page in enumerate(reader.pages, start=1):
        if only_pages is not None and number not in only_pages:
            continue
        try:
            texts.append(clean(page.extract_text() or ""))
            numbers.append(number)
        except Exception:
            # One broken page shouldn't kill the whole document, but it must
            # not vanish silently either (that's how I lost 14 pages once).
            failed.append(number)

    # Second pass: these need all pages of the document at once.
    texts = strip_running_headers(texts)
    texts = rejoin_split_words(texts)

    pages, refs = [], 0
    for number, text in zip(numbers, texts):
        if len(text.split()) < MIN_WORDS:
            continue
        if looks_like_references(text):
            refs += 1
            continue
        pages.append({"doc_id": doc_id, "page": number, "text": text})
    return pages, len(reader.pages), refs, failed


def main() -> None:
    print(f"{'doc':40s} {'pdf pages':>9s} {'kept':>5s} {'refs':>5s} {'failed':>6s}  time")
    totals = [0, 0, 0, 0]
    for s in load_sources():
        if not (PDF_DIR / f"{s['id']}.pdf").exists():
            print(f"{s['id']:40s}  missing PDF, run ingest.download first")
            continue
        start = time.perf_counter()
        pages, total, refs, failed = parse_pdf(s["id"], parse_page_ranges(s.get("pages")))
        write_jsonl(PAGES_DIR / f"{s['id']}.jsonl", pages)
        line = f"{s['id']:40s} {total:9d} {len(pages):5d} {refs:5d} {len(failed):6d}  {time.perf_counter() - start:.0f}s"
        if failed:
            line += f"  failed pages: {failed}"
        print(line)
        totals[0] += total
        totals[1] += len(pages)
        totals[2] += refs
        totals[3] += len(failed)
    print(f"{'TOTAL':40s} {totals[0]:9d} {totals[1]:5d} {totals[2]:5d} {totals[3]:6d}")


if __name__ == "__main__":
    main()
