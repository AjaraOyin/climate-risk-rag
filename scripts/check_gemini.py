"""Prove my Gemini key works and see which models I can use.

Run from the repo root:
    python -m scripts.check_gemini          # list models + test calls
    python -m scripts.check_gemini --list   # list models only (no quota used)

Listing models is free. The test calls cost one embedding request and one
generation request; running the script again costs nothing because both
results come back from the on-disk cache.
"""

import sys
import time

from app import gemini
from app.config import get_settings, utf8_console


def list_models() -> None:
    """Print every model my key can see, split by what it can do.

    Careful: "listed" does not mean "usable". gemini-2.5-flash-lite shows up
    here but returns 404 "no longer available to new users" when called. So
    before putting a model in .env, run the test calls below with it.
    """
    client = gemini.get_client()
    gen, emb = [], []
    for m in client.models.list():
        actions = m.supported_actions or []
        name = m.name.removeprefix("models/")
        if "embedContent" in actions:
            emb.append((name, m.input_token_limit))
        if "generateContent" in actions:
            gen.append((name, m.input_token_limit))

    print(f"Embedding models ({len(emb)}):")
    for name, limit in sorted(emb):
        print(f"  {name:45s} input limit {limit}")
    print(f"\nGeneration models ({len(gen)}):")
    for name, limit in sorted(gen):
        print(f"  {name:45s} input limit {limit}")
    print("\nNote: some listed models are retired for new projects and return 404; test before using.")


def timed(label: str, fn):
    start = time.perf_counter()
    result = fn()
    print(f"  {label}: {time.perf_counter() - start:.2f}s")
    return result


def test_calls() -> None:
    s = get_settings()
    print(f"\nEMBED_MODEL={s.embed_model!r}  GEN_MODEL={s.gen_model!r}  CACHE_DIR={s.cache_dir!r}")

    text = "Floods and droughts are becoming more frequent in East Africa."
    print("\nEmbedding one sentence (second call should hit the cache):")
    vec = timed("first call ", lambda: gemini.embed([text], task_type="RETRIEVAL_DOCUMENT")[0])
    timed("second call", lambda: gemini.embed([text], task_type="RETRIEVAL_DOCUMENT")[0])
    print(f"  dimensions: {len(vec)}, first values: {[round(v, 4) for v in vec[:4]]}")

    prompt = "In one sentence, what is the difference between a meteorological and a hydrological drought?"
    print("\nGenerating one answer (second call should hit the cache):")
    answer = timed("first call ", lambda: gemini.generate(prompt))
    timed("second call", lambda: gemini.generate(prompt))
    print(f"  answer: {answer.strip()}")


if __name__ == "__main__":
    utf8_console()
    list_models()
    if "--list" not in sys.argv:
        test_calls()
