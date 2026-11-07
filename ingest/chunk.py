"""Split parsed pages into ~400-token chunks with overlap.

    python -m ingest.chunk

Output: data/chunks.jsonl, one chunk per line with all the metadata a
citation needs (title, publisher, year, page, url) plus the filters
(hazard, region, year).

Design choice: a chunk never crosses a page boundary. That costs a few
smaller chunks at page ends, but every chunk has exactly one page number,
so citations always point at the right page.
"""

import re
from statistics import mean, median

from app.gemini import estimate_tokens
from ingest.common import CHUNKS_FILE, PAGES_DIR, load_sources, read_jsonl, write_jsonl

TARGET_TOKENS = 400  # aim for chunks about this big
OVERLAP_TOKENS = 60  # repeat roughly the last sentence or two in the next chunk
MAX_OVERLAP_SENTENCE = 150  # ...but never carry over a single sentence longer than this
MIN_TOKENS = 100  # a leftover smaller than this gets merged into the previous chunk

# A sentence ends with . ! or ? followed by a space and a capital letter,
# digit, quote or bracket. Not perfect (e.g. "et al. Smith"), but good enough.
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_sentences(text: str) -> list[str]:
    """Flatten line breaks and split into sentences.

    pypdf puts a newline at the end of every printed line, which means nothing
    for meaning, so I join everything into one line first.
    """
    flat = re.sub(r"\s+", " ", text).strip()
    sentences = []
    for s in SENTENCE_END.split(flat):
        # Tables and lists can produce one giant "sentence". Cut it into
        # word windows so no single piece is bigger than a chunk.
        if estimate_tokens(s) > TARGET_TOKENS:
            sentences.extend(split_words(s, TARGET_TOKENS))
        elif s:
            sentences.append(s)
    return sentences


def split_words(text: str, max_tokens: int) -> list[str]:
    words = text.split()
    pieces, current = [], []
    for w in words:
        if current and estimate_tokens(" ".join(current + [w])) > max_tokens:
            pieces.append(" ".join(current))
            current = []
        current.append(w)
    if current:
        pieces.append(" ".join(current))
    return pieces


def tail_for_overlap(sentences: list[str]) -> list[str]:
    """The last few sentences of a chunk, up to OVERLAP_TOKENS in total.

    Repeating them at the start of the next chunk means a fact that sits on
    a chunk border is still fully inside at least one chunk.

    The last sentence is always carried over (unless it's huge), even if it
    alone is over budget. Otherwise a long academic sentence at the end of a
    chunk would mean no overlap at all.
    """
    tail: list[str] = []
    for s in reversed(sentences):
        if not tail:
            if estimate_tokens(s) > MAX_OVERLAP_SENTENCE:
                break
        elif estimate_tokens(" ".join([s] + tail)) > OVERLAP_TOKENS:
            break
        tail.insert(0, s)
    return tail


def chunk_page(text: str) -> list[str]:
    """Pack sentences into chunks of about TARGET_TOKENS."""
    chunks: list[list[str]] = []
    current: list[str] = []
    fresh = 0  # sentences in `current` that aren't just overlap from the previous chunk

    for s in split_sentences(text):
        if fresh and estimate_tokens(" ".join(current + [s])) > TARGET_TOKENS:
            chunks.append(current)
            current = tail_for_overlap(current)
            fresh = 0
        current.append(s)
        fresh += 1

    if fresh:
        leftover = " ".join(current)
        if chunks and estimate_tokens(leftover) < MIN_TOKENS:
            # Too small to stand alone: glue the new sentences onto the last chunk.
            chunks[-1].extend(current[len(current) - fresh :])
        else:
            chunks.append(current)

    return [" ".join(c) for c in chunks]


def build_chunks(source: dict) -> list[dict]:
    """Chunk every page of one document and attach its metadata."""
    rows = []
    for page in read_jsonl(PAGES_DIR / f"{source['id']}.jsonl"):
        for i, text in enumerate(chunk_page(page["text"])):
            rows.append(
                {
                    "id": f"{source['id']}:p{page['page']}:c{i}",
                    "doc_id": source["id"],
                    "title": source["title"],
                    "publisher": source["publisher"],
                    "year": source["year"],
                    "hazard": source["hazard"],
                    "region": source["region"],
                    "page": page["page"],
                    "url": source["url"],
                    "text": text,
                }
            )
    return rows


def main() -> None:
    sources = load_sources()
    chunks, pages_seen = [], 0
    print(f"{'doc':38s} {'pages':>5s} {'chunks':>6s}")
    for s in sources:
        rows = build_chunks(s)
        pages = len({r["page"] for r in rows})
        pages_seen += pages
        chunks.extend(rows)
        print(f"{s['id']:38s} {pages:5d} {len(rows):6d}")

    write_jsonl(CHUNKS_FILE, chunks)

    sizes = [estimate_tokens(c["text"]) for c in chunks]
    words = [len(c["text"].split()) for c in chunks]
    print(f"\nDocuments: {len(sources)}")
    print(f"Pages:     {pages_seen}")
    print(f"Chunks:    {len(chunks)}")
    print(f"Chunk size (estimated tokens): mean {mean(sizes):.0f}, median {median(sizes):.0f}, min {min(sizes)}, max {max(sizes)}")
    print(f"Chunk size (words):            mean {mean(words):.0f}")
    print(f"Total tokens to embed:         ~{sum(sizes):,}")
    print(f"Saved to {CHUNKS_FILE.relative_to(CHUNKS_FILE.parent.parent)}")


if __name__ == "__main__":
    main()
