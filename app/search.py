"""Hybrid search over the Qdrant collection: dense + BM25, fused with RRF.

How a hybrid query works:
1. Dense branch: embed the question with Gemini and find the nearest chunks
   by meaning (good at paraphrases: "dry spell" ~ "drought").
2. Sparse branch: BM25 keyword match (good at exact terms: "PDNA", "Derna",
   "SPEI", numbers).
3. Reciprocal Rank Fusion: each chunk gets sum(1 / (k + rank)) over the
   branches it appears in. Only ranks matter, not raw scores, which is handy
   because cosine scores (0-1) and BM25 scores (0-20+) aren't comparable.
   Qdrant counts ranks from 0, so a chunk that is 1st in dense and 3rd in
   sparse scores 1/60 + 1/62 = 0.0328 (I checked this against the CLI).
   Trade-off: a chunk found by only ONE branch can never beat 1/60, so RRF
   rewards agreement between the branches over one strong vote.

CLI, for trying queries by hand:
    python -m app.search "how are droughts measured?"
    python -m app.search "flood losses in Pakistan" --hazard flood --region south-asia --explain
    python -m app.search                     # interactive: type queries, empty line to quit
"""

import argparse
import textwrap
from dataclasses import dataclass
from functools import lru_cache

from qdrant_client import QdrantClient, models

from app import gemini, sparse
from app.config import get_settings, utf8_console

DENSE = "dense"  # vector names inside each Qdrant point (shared with ingest/index.py)
SPARSE = "sparse"
RRF_K = 60  # the constant from the original RRF paper; bigger = flatter weighting of ranks
PREFETCH = 20  # candidates each branch hands to the fusion step
TIE_MARGIN = 5  # extra results fetched so ties at the cut-off are resolved by my rule, not by chance
MODES = ("hybrid", "dense", "sparse")


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    title: str
    publisher: str
    year: int
    page: int
    url: str
    hazard: str
    region: str
    text: str
    score: float

    @property
    def link(self) -> str:
        """Most PDF viewers jump straight to the page with #page=N."""
        return f"{self.url}#page={self.page}"


@lru_cache
def get_qdrant() -> QdrantClient:
    s = get_settings()
    if not s.qdrant_url:
        raise RuntimeError("QDRANT_URL is not set.")
    # 60s: generous enough for index.py's 50-point uploads on a slow connection.
    return QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key, timeout=60)


@lru_cache(maxsize=256)
def query_embedding(query: str) -> tuple[float, ...]:
    """Embed a question (cached in memory, and on disk locally via gemini.py).

    RETRIEVAL_QUERY tells Gemini this is a question, not a passage; the
    model embeds the two kinds of text slightly differently so they meet.
    Returned as a tuple because lru_cache needs immutable values.
    """
    return tuple(gemini.embed([query], task_type="RETRIEVAL_QUERY", max_tries=2)[0])


def build_filter(
    hazard: str | None = None,
    region: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
) -> models.Filter | None:
    """Turn the optional UI filters into a Qdrant filter (None = no filter)."""
    must = []
    if hazard:
        # A report tagged "both" covers floods AND droughts, so it should
        # show up when either one is selected.
        must.append(models.FieldCondition(key="hazard", match=models.MatchAny(any=[hazard, "both"])))
    if region:
        must.append(models.FieldCondition(key="region", match=models.MatchValue(value=region)))
    if year_from or year_to:
        must.append(models.FieldCondition(key="year", range=models.Range(gte=year_from, lte=year_to)))
    return models.Filter(must=must) if must else None


def _sparse_query(query: str) -> models.SparseVector:
    indices, values = sparse.query_vector(query)
    return models.SparseVector(indices=indices, values=values)


def search(
    query: str,
    k: int = 5,
    mode: str = "hybrid",
    hazard: str | None = None,
    region: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
) -> list[Hit]:
    """Return the top-k chunks for a question.

    mode="dense" or "sparse" runs one branch alone; I use those in the
    evaluation to show what the hybrid adds.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")

    client = get_qdrant()
    name = get_settings().qdrant_collection
    flt = build_filter(hazard, region, year_from, year_to)

    if mode == "sparse":
        # Keyword-only search needs no Gemini call at all.
        result = client.query_points(name, query=_sparse_query(query), using=SPARSE, query_filter=flt, limit=k + TIE_MARGIN)
    elif mode == "dense":
        result = client.query_points(
            name, query=list(query_embedding(query)), using=DENSE, query_filter=flt, limit=k + TIE_MARGIN
        )
    else:
        # Filters go inside each branch: filtering only after fusion could
        # leave fewer than k results.
        result = client.query_points(
            name,
            prefetch=[
                models.Prefetch(query=list(query_embedding(query)), using=DENSE, filter=flt, limit=PREFETCH),
                models.Prefetch(query=_sparse_query(query), using=SPARSE, filter=flt, limit=PREFETCH),
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=RRF_K)),
            limit=k + TIE_MARGIN,
        )

    return top_k_stable([_to_hit(p) for p in result.points], k)


def top_k_stable(hits: list[Hit], k: int) -> list[Hit]:
    """Sort by score, break ties by chunk id, keep the top k.

    RRF scores tie all the time: a chunk ranked 1st by dense only and one
    ranked 1st by sparse only both score exactly 1/60. Qdrant returns tied
    points in no fixed order, and I measured 6 different orders in 8 runs of
    the same question. That changed the prompt (so the cache missed and a
    user could get a different answer) and could even flip eval scores.
    The chunk id as tie-breaker makes the same question give the same result.
    """
    ordered = sorted(hits, key=lambda h: (-round(h.score, 9), h.chunk_id))
    return ordered[:k]


def _to_hit(point) -> Hit:
    p = point.payload
    return Hit(
        chunk_id=p["chunk_id"],
        doc_id=p["doc_id"],
        title=p["title"],
        publisher=p["publisher"],
        year=p["year"],
        page=p["page"],
        url=p["url"],
        hazard=p["hazard"],
        region=p["region"],
        text=p["text"],
        score=point.score,
    )


# ---------------------------------------------------------------------------
# Command-line tool
# ---------------------------------------------------------------------------


def _ranks(query: str, mode: str, filters: dict) -> dict[str, int]:
    """chunk_id -> rank (1-based) in a single branch, for --explain."""
    hits = search(query, k=PREFETCH, mode=mode, **filters)
    return {h.chunk_id: i for i, h in enumerate(hits, start=1)}


def show(query: str, k: int, mode: str, explain: bool, filters: dict) -> None:
    hits = search(query, k=k, mode=mode, **filters)
    if not hits:
        print("No results (check the filters).")
        return

    dense_ranks = sparse_ranks = {}
    if explain and mode == "hybrid":
        dense_ranks = _ranks(query, "dense", filters)
        sparse_ranks = _ranks(query, "sparse", filters)

    for i, h in enumerate(hits, start=1):
        line = f"\n[{i}] score {h.score:.4f}  {h.publisher}, {h.year} - {h.title[:70]}  (page {h.page})"
        if explain and mode == "hybrid":
            d = dense_ranks.get(h.chunk_id, "-")
            s = sparse_ranks.get(h.chunk_id, "-")
            line += f"\n    dense rank {d}, sparse rank {s}"
        print(line)
        print(textwrap.indent(textwrap.fill(h.text[:300] + "...", width=100), "    "))
        print(f"    {h.link}")


def main() -> None:
    utf8_console()
    parser = argparse.ArgumentParser(description="Try hybrid search from the terminal.")
    parser.add_argument("query", nargs="*", help="the question (leave empty for interactive mode)")
    parser.add_argument("-k", type=int, default=5, help="number of results")
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    parser.add_argument("--hazard", choices=["flood", "drought"])
    parser.add_argument("--region", help="e.g. global, east-africa, south-asia, asia, europe, north-africa")
    parser.add_argument("--from", dest="year_from", type=int, help="earliest publication year")
    parser.add_argument("--to", dest="year_to", type=int, help="latest publication year")
    parser.add_argument("--explain", action="store_true", help="show each hit's dense and sparse rank")
    args = parser.parse_args()

    filters = {"hazard": args.hazard, "region": args.region, "year_from": args.year_from, "year_to": args.year_to}
    if args.query:
        show(" ".join(args.query), args.k, args.mode, args.explain, filters)
        return

    while True:
        query = input("\nQuestion (empty to quit): ").strip()
        if not query:
            break
        show(query, args.k, args.mode, args.explain, filters)


if __name__ == "__main__":
    main()
