"""Embed every chunk and upload it to Qdrant, with dense + sparse vectors.

    python -m ingest.index --estimate    # plan only: how many calls, how long (no quota used)
    python -m ingest.index --limit 50    # small smoke test: first 50 chunks only
    python -m ingest.index               # everything; safe to stop and re-run
    python -m ingest.index --budget 900  # embed at most 900 new chunks this run
    python -m ingest.index --recreate    # wipe the collection and start over

Quota note (measured, not guessed): Gemini counts every text in a batch as
one request toward the daily limit, so 1,000 requests/day = 1,000 chunks/day.
Questions typed into the app use the same daily pool, which is why --budget
exists: I leave some headroom for testing search on indexing days.

Resuming: every embedding lands in the on-disk cache (cache/gemini) the
moment it comes back, and Qdrant point ids are derived from the chunk id, so
re-uploading a chunk just overwrites it. After a crash or a used-up daily
quota I simply run the same command again: cached chunks cost nothing.
"""

import argparse
import logging
import math
import sys
import time
import uuid
from datetime import datetime

from qdrant_client import QdrantClient, models

from app import gemini, sparse
from app.config import get_settings
from app.search import DENSE, SPARSE  # vector names, shared with the search code
from app.search import get_qdrant as _shared_qdrant
from ingest.common import CHUNKS_FILE, keep_awake, read_jsonl

BATCH = gemini.EMBED_BATCH_SIZE  # chunks per embedding request
TASK = "RETRIEVAL_DOCUMENT"  # tells Gemini these are passages to be searched, not questions
EMBED_RPD = 1000  # embedding requests per day, from my AI Studio rate-limit page
# (each chunk is one request, see the note at the top)


def embed_text(chunk: dict) -> str:
    """What actually gets embedded: a one-line source header, then the chunk.

    The header gives the embedding context the chunk text may lack (a chunk
    from the Pakistan PDNA might never say "Pakistan" itself).
    """
    return f"{chunk['title']} ({chunk['publisher']}, {chunk['year']})\n{chunk['text']}"


def point_id(chunk_id: str) -> str:
    """Qdrant wants a UUID or an integer, so I derive a stable UUID from the chunk id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def get_qdrant() -> QdrantClient:
    if not get_settings().qdrant_url:
        sys.exit("QDRANT_URL is not set in .env")
    return _shared_qdrant()


def ensure_collection(client: QdrantClient, name: str, dim: int, recreate: bool) -> None:
    """Create the collection (if needed) with one dense and one sparse vector."""
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
        print(f"Deleted collection {name}")
    if client.collection_exists(name):
        return

    client.create_collection(
        collection_name=name,
        vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        # modifier=IDF: Qdrant keeps document frequencies for every term and
        # applies IDF at query time, which together with my BM25 term weights
        # (app/sparse.py) gives BM25 scoring.
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    # Payload indexes make filtering by these fields fast.
    for field, kind in [
        ("hazard", models.PayloadSchemaType.KEYWORD),
        ("region", models.PayloadSchemaType.KEYWORD),
        ("doc_id", models.PayloadSchemaType.KEYWORD),
        ("year", models.PayloadSchemaType.INTEGER),
    ]:
        client.create_payload_index(name, field_name=field, field_schema=kind)
    print(f"Created collection {name} (dense {dim}d cosine + sparse BM25/IDF, payload indexes)")


def to_point(chunk: dict, vector: list[float], avg_len: float) -> models.PointStruct:
    indices, values = sparse.doc_vector(chunk["text"], avg_len)
    payload = {k: v for k, v in chunk.items() if k != "id"}
    payload["chunk_id"] = chunk["id"]
    return models.PointStruct(
        id=point_id(chunk["id"]),
        vector={DENSE: vector, SPARSE: models.SparseVector(indices=indices, values=values)},
        payload=payload,
    )


def estimate(chunks: list[dict]) -> None:
    """Print how much work is left and how it compares with my quota."""
    s = get_settings()
    todo = [c for c in chunks if not gemini.is_cached(embed_text(c), TASK)]
    est_tokens = sum(gemini.estimate_tokens(embed_text(c)) for c in todo)

    # Calibrate my "4 characters per token" guess with Gemini's real tokenizer,
    # on a sample. countTokens is a separate, free endpoint.
    sample = chunks[:: max(1, len(chunks) // 40)][:40]
    real = gemini.get_client().models.count_tokens(model=s.embed_model, contents=[embed_text(c) for c in sample]).total_tokens
    guessed = sum(gemini.estimate_tokens(embed_text(c)) for c in sample)
    ratio = real / guessed
    tokens = est_tokens * ratio

    requests = math.ceil(len(todo) / BATCH)
    minutes_tpm = tokens / s.embed_tpm_limit
    minutes_rpm = requests / s.embed_rpm_limit

    print(f"Chunks:            {len(chunks)} total, {len(chunks) - len(todo)} already cached, {len(todo)} to embed")
    print(f"Token calibration: real/estimated = {real}/{guessed} = {ratio:.2f} on {len(sample)} sample chunks")
    print(f"Tokens to embed:   ~{tokens:,.0f}")
    print(f"Requests:          {requests} batches of up to {BATCH} chunks")
    print(f"Time at my limits: {minutes_tpm:.0f} min by tokens/min ({s.embed_tpm_limit:,}), "
          f"{minutes_rpm:.1f} min by requests/min ({s.embed_rpm_limit})")
    # Measured on the first full run: every chunk counts toward the daily limit.
    print(f"Daily limit:       {EMBED_RPD} chunks/day -> {math.ceil(len(todo) / EMBED_RPD)} day(s) "
          f"({math.ceil(len(todo) / 900)} with --budget 900 to keep headroom for testing)")


def prune(client: QdrantClient, collection: str, chunks: list[dict]) -> int:
    """Delete points whose chunk no longer exists in chunks.jsonl.

    Upserting only adds or overwrites. If re-chunking a page produces fewer
    chunks than before (say c0-c2 instead of c0-c3), the old c3 would stay in
    Qdrant forever and keep showing up in search. Returns how many I removed.
    """
    wanted = {point_id(c["id"]) for c in chunks}
    stale = []
    offset = None
    while True:
        # scroll pages through every point id, 1000 at a time
        points, offset = client.scroll(collection, limit=1000, offset=offset, with_payload=False, with_vectors=False)
        stale.extend(p.id for p in points if str(p.id) not in wanted)
        if offset is None:
            break
    if stale:
        client.delete(collection, points_selector=models.PointIdsList(points=stale))
    return len(stale)


def run(chunks: list[dict], avg_len: float, recreate: bool, budget: int | None, complete: bool) -> None:
    """Embed and upload `chunks`. `complete` means this is the whole corpus,
    so points not in it may be pruned at the end."""
    s = get_settings()
    client = get_qdrant()
    done = 0
    spent = 0  # chunks that were NOT in the cache, i.e. cost quota this run
    start = time.perf_counter()
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i : i + BATCH]
        new = sum(not gemini.is_cached(embed_text(c), TASK) for c in batch)
        if budget is not None and spent + new > budget:
            print(f"\nBudget of {budget} new chunks reached. {done}/{len(chunks)} chunks uploaded.")
            print("Run the same command again (tomorrow, if the daily quota is low) to continue.")
            return
        try:
            vectors = gemini.embed([embed_text(c) for c in batch], task_type=TASK)
        except gemini.GeminiUnavailableError as err:
            print(f"\nStopped: {err}")
            print(f"{done}/{len(chunks)} chunks uploaded. Run the same command again later to continue.")
            sys.exit(2)

        if i == 0:
            ensure_collection(client, s.qdrant_collection, dim=len(vectors[0]), recreate=recreate)
        client.upsert(s.qdrant_collection, points=[to_point(c, v, avg_len) for c, v in zip(batch, vectors)])

        done += len(batch)
        spent += new
        elapsed = time.perf_counter() - start
        # Wall-clock time too, so a long gap (e.g. the laptop sleeping) is easy to spot.
        clock = datetime.now().strftime("%H:%M:%S")
        print(f"  {clock}  {done:5d}/{len(chunks)} chunks  ({spent} new, {elapsed / 60:.1f} min)", flush=True)

    if complete:
        removed = prune(client, s.qdrant_collection, chunks)
        if removed:
            print(f"Removed {removed} stale points left over from an older chunking.")
    count = client.count(s.qdrant_collection, exact=True).count
    print(f"\nDone. Collection '{s.qdrant_collection}' now holds {count} points.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--estimate", action="store_true", help="only print the plan")
    parser.add_argument("--limit", type=int, help="only index the first N chunks")
    parser.add_argument("--recreate", action="store_true", help="delete and recreate the collection first")
    parser.add_argument("--budget", type=int, help="stop after embedding this many new (uncached) chunks")
    args = parser.parse_args()
    # Show the Gemini helper's throttle and retry messages, with timestamps.
    logging.basicConfig(level=logging.INFO, format="  %(asctime)s  %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpx2", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    chunks = list(read_jsonl(CHUNKS_FILE))
    # BM25 needs the average chunk length over the WHOLE corpus, even when
    # --limit only indexes a few chunks, so a test run scores like the real one.
    avg_len = sum(len(sparse.tokenize(c["text"])) for c in chunks) / len(chunks)
    if args.limit:
        chunks = chunks[: args.limit]

    if args.estimate:
        estimate(chunks)
    else:
        print(f"Average chunk length: {avg_len:.0f} terms (used for BM25 length correction)")
        with keep_awake():
            run(chunks, avg_len, recreate=args.recreate, budget=args.budget, complete=not args.limit)


if __name__ == "__main__":
    main()
