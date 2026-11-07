"""BM25-style sparse vectors, built by hand (no model, no extra dependency).

Used by both ingest/index.py (for chunks) and the server (for queries), so
the two must tokenize exactly the same way.

How the scoring works:
  BM25 score = sum over query terms of  IDF(term) * TF_part(term, doc)

- IDF ("how rare is this word across all chunks") is computed by Qdrant on
  the server, because the collection's sparse vector uses modifier=IDF.
- TF_part is what I store as the value in each chunk's sparse vector:
  BM25's saturated term frequency, so the 10th mention of "flood" adds much
  less than the 1st, and long chunks don't win just by being long.
- A query vector simply has value 1.0 for each of its terms.
"""

import re
import zlib

# BM25's two standard knobs.
K1 = 1.2  # how quickly repeated words stop adding score
B = 0.75  # how strongly to correct for chunk length

# Small English stopword list: words too common to tell chunks apart.
STOPWORDS = set(
    """
    a about above after again against all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further had
    has have having he her here hers him his how i if in into is it its itself just may me might more
    most must my no nor not now of off on once only or other our ours out over own same she should so
    some such than that the their theirs them then there these they this those through to too under
    until up upon us very was we were what when where which while who whom why will with within would
    you your yours per via etc eg ie
    """.split()
)

TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")  # words and numbers like 1.5 or 2022


def stem(word: str) -> str:
    """A tiny plural-stripper: floods -> flood, droughts -> drought.

    Not a real stemmer (that would be a dependency), just the one rule that
    matters most for matching. Leaves "loss", "crisis", "status" alone.
    """
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        if word.endswith("ies") and len(word) > 4:
            return word[:-3] + "y"  # countries -> country
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Lowercase, split into words, drop stopwords and 1-letter tokens, stem."""
    words = TOKEN.findall(text.lower())
    return [stem(w) for w in words if len(w) > 1 and w not in STOPWORDS]


def token_id(token: str) -> int:
    """Map a word to a stable integer id (Qdrant sparse indices are uint32).

    crc32 gives the same number on every machine and every run, unlike
    Python's built-in hash(), which changes between runs. Two different words
    could collide on the same id, but with ~4 billion slots that's rare.
    """
    return zlib.crc32(token.encode("utf-8"))


def count_terms(text: str) -> dict[int, int]:
    counts: dict[int, int] = {}
    for tok in tokenize(text):
        tid = token_id(tok)
        counts[tid] = counts.get(tid, 0) + 1
    return counts


def doc_vector(text: str, avg_len: float) -> tuple[list[int], list[float]]:
    """Sparse vector for a chunk: (indices, values) with BM25 term weights.

    avg_len is the average chunk length in tokens across the whole corpus,
    computed once in index.py.
    """
    counts = count_terms(text)
    length = sum(counts.values())
    norm = K1 * (1 - B + B * length / avg_len)
    indices = list(counts)
    values = [tf * (K1 + 1) / (tf + norm) for tf in counts.values()]
    return indices, values


def query_vector(text: str) -> tuple[list[int], list[float]]:
    """Sparse vector for a question: every distinct term gets weight 1."""
    indices = sorted(set(count_terms(text)))
    return indices, [1.0] * len(indices)
