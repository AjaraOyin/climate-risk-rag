"""The web app: one FastAPI app that runs unchanged on Vercel, Render or my laptop.

    uvicorn app.main:app --reload      # locally, then open http://127.0.0.1:8000

Routes:
    GET  /          the chat page
    POST /ask       answer a question (rate-limited, cached)
    POST /feedback  thumbs up / down on an answer
    GET  /health    is the app up, can it reach Qdrant?
    GET  /stats     small monitoring page

Nothing is written to the server's disk: logs, feedback, rate limits and the
answer cache all live in the database (DATABASE_URL), because Vercel and
Render both wipe their disks.
"""

import hashlib
import html
import json
import logging
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from app import db, gemini, rag
from app.config import get_settings
from app.search import get_qdrant

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"

# Must match the regions in ingest/sources.yaml (a test checks this).
REGIONS = ("global", "asia", "europe", "east-africa", "south-asia", "north-africa")

BUSY = "The AI service is busy right now. Please try again in a minute."
QUOTA_GONE = "This demo has used up today's free AI quota. Please come back tomorrow."

app = FastAPI(title="Climate Risk RAG", docs_url=None, redoc_url=None)


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    hazard: Literal["flood", "drought"] | None = None
    region: str | None = None
    year_from: int | None = Field(default=None, ge=1990, le=2100)
    year_to: int | None = Field(default=None, ge=1990, le=2100)

    @field_validator("region")
    @classmethod
    def known_region(cls, value: str | None) -> str | None:
        if value and value not in REGIONS:
            raise ValueError(f"region must be one of {', '.join(REGIONS)}")
        return value or None


class FeedbackRequest(BaseModel):
    question_id: int
    rating: Literal["up", "down"]


@app.exception_handler(RequestValidationError)
def bad_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    """A short readable message instead of FastAPI's long validation dump."""
    first = exc.errors()[0]
    field = first["loc"][-1] if first.get("loc") else "request"
    return JSONResponse({"error": f"Invalid {field}: {first['msg']}"}, status_code=422)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def client_ip(request: Request) -> str:
    """The visitor's IP. Vercel puts it in x-real-ip; Render appends it as the
    last entry of x-forwarded-for (earlier entries can be faked by the client)."""
    if request.headers.get("x-real-ip"):
        return request.headers["x-real-ip"].strip()
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


# Bump this when the shape or content of a response changes, so cached
# answers made by older code stop being served. 2: snippets match the claim.
CACHE_VERSION = 2


def cache_key(question: str, filters: dict, model: str) -> str:
    """Same question (ignoring case and spacing) + same filters + same model."""
    normalised = " ".join(question.lower().split())
    raw = json.dumps({"q": normalised, "f": filters, "m": model, "v": CACHE_VERSION}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def safely(action, default=None):
    """Run a database call; if the database is down, log it and carry on.
    Logging and caching are nice to have, answering the question is the point."""
    try:
        return action()
    except Exception as err:  # noqa: BLE001 - any DB problem, any driver
        log.warning("Database problem: %s", err)
        return default


class MemoryLimiter:
    """Backup rate limiter for when the database can't be reached.

    Only per instance (so weaker than the database count), but better than
    letting a stranger burn my quota whenever the database hiccups.
    """

    def __init__(self):
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def count(self, ip_hash: str, window: float = 3600) -> int:
        with self.lock:
            hits = self.hits[ip_hash]
            while hits and time.time() - hits[0] > window:
                hits.popleft()
            return len(hits)

    def add(self, ip_hash: str) -> None:
        with self.lock:
            self.hits[ip_hash].append(time.time())


memory_limiter = MemoryLimiter()


def over_limit(ip_hash: str) -> str | None:
    """A friendly message if this visitor (or everyone today) has asked too much."""
    s = get_settings()
    per_ip = safely(lambda: db.recent_requests(ip_hash, hours=1))
    if per_ip is None:
        per_ip = memory_limiter.count(ip_hash)
    if per_ip >= s.asks_per_ip_per_hour:
        return f"You've asked {s.asks_per_ip_per_hour} new questions this hour. Please try again a bit later."
    today = safely(lambda: db.recent_requests(hours=24), default=0)
    if today >= s.asks_per_day:
        return QUOTA_GONE
    return None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.post("/ask")
def ask(body: AskRequest, request: Request) -> JSONResponse:
    question = " ".join(body.question.split())
    filters = {k: v for k, v in body.model_dump(exclude={"question"}).items() if v is not None}
    model = get_settings().gen_model
    ip_hash = db.hash_ip(client_ip(request))
    key = cache_key(question, filters, model)

    # 1. Asked before? Free, instant, and doesn't count toward the limits.
    cached = safely(lambda: db.cache_get(key))
    if cached:
        qid = safely(lambda: db.log_question(ip_hash, question, filters, 0, None, model, cached=True))
        return JSONResponse({**cached, "question_id": qid, "cached": True})

    # 2. Protect the free quota.
    message = over_limit(ip_hash)
    if message:
        return JSONResponse({"error": message}, status_code=429)
    memory_limiter.add(ip_hash)

    # 3. Answer. Few retries: a visitor shouldn't wait through a minute of backoff.
    try:
        result = rag.answer(question, max_tries=2, fallback=get_settings().fallback_model, **filters)
    except gemini.GeminiQuotaError as err:
        safely(lambda: db.log_question(ip_hash, question, filters, None, None, model, False, error=str(err)[:300]))
        status_text = QUOTA_GONE if "PerDay" in str(err) else BUSY
        return JSONResponse({"error": status_text}, status_code=503)
    except gemini.GeminiUnavailableError as err:
        safely(lambda: db.log_question(ip_hash, question, filters, None, None, model, False, error=str(err)[:300]))
        return JSONResponse({"error": BUSY}, status_code=503)
    except Exception as err:  # noqa: BLE001 - never show a stack trace to a visitor
        log.exception("Unexpected error while answering")
        safely(lambda: db.log_question(ip_hash, question, filters, None, None, model, False, error=repr(err)[:300]))
        return JSONResponse({"error": "Something went wrong on my side. Please try again."}, status_code=500)

    response = {
        "answer": result["answer"],
        "citations": result["citations"],
        "grounded": result["grounded"],
        "latency_ms": result["latency_ms"],
        "model": result["model"],
    }
    safely(lambda: db.cache_put(key, response))
    qid = safely(
        lambda: db.log_question(
            ip_hash, question, filters, result["latency_ms"], len(result["retrieved"]), result["model"], cached=False
        )
    )
    return JSONResponse({**response, "question_id": qid, "cached": False})


@app.post("/feedback")
def feedback(body: FeedbackRequest) -> JSONResponse:
    saved = safely(lambda: db.log_feedback(body.question_id, 1 if body.rating == "up" else -1))
    if saved is None:
        return JSONResponse({"error": "Couldn't save your feedback right now."}, status_code=503)
    if not saved:
        return JSONResponse({"error": "Unknown question."}, status_code=404)
    return JSONResponse({"ok": True})


@app.get("/health")
def health() -> JSONResponse:
    """Cheap check for uptime monitors: config present and Qdrant reachable."""
    s = get_settings()
    try:
        qdrant = "ok" if get_qdrant().collection_exists(s.qdrant_collection) else "collection missing"
    except Exception as err:  # noqa: BLE001
        qdrant = f"error: {type(err).__name__}"
    ok = qdrant == "ok" and bool(s.gemini_api_key and s.gen_model and s.embed_model)
    return JSONResponse(
        {"status": "ok" if ok else "degraded", "qdrant": qdrant, "model": s.gen_model},
        status_code=200 if ok else 503,
    )


@app.get("/stats", response_class=HTMLResponse)
def stats_page() -> HTMLResponse:
    data = safely(db.stats)
    if data is None:
        return HTMLResponse(_page("Stats", "<p>The stats database can't be reached right now.</p>"), status_code=503)

    rate = f"{100 * data['thumbs_up_rate']:.0f}%" if data["thumbs_up_rate"] is not None else "no votes yet"
    latency = f"{data['median_latency_ms'] / 1000:.1f} s" if data["median_latency_ms"] is not None else "n/a"
    cards = [
        ("Questions asked", data["total"]),
        ("Served from cache", data["cached"]),
        ("Median answer time", latency),
        ("Thumbs up rate", f"{rate} ({data['thumbs_up']} up, {data['thumbs_down']} down)"),
        ("Errors", data["errors"]),
    ]
    card_html = "".join(f"<div class='card'><span>{html.escape(k)}</span><b>{html.escape(str(v))}</b></div>" for k, v in cards)

    rows = []
    for r in data["recent"]:
        if r["error"]:
            status = "error"
        elif r["cached"]:
            status = "cached"
        else:
            status = f"{r['latency_ms'] / 1000:.1f} s" if r["latency_ms"] is not None else ""
        vote = {None: "", 0: "", 1: "+1"}.get(r["feedback"], str(r["feedback"]))
        rows.append(
            f"<tr><td>{html.escape(r['ts'][:16].replace('T', ' '))}</td><td>{html.escape(r['question'])}</td>"
            f"<td>{html.escape(status)}</td><td>{html.escape(vote)}</td></tr>"
        )
    table = (
        "<h2>Last 20 questions</h2><table><tr><th>Time (UTC)</th><th>Question</th><th>Result</th><th>Votes</th></tr>"
        + "".join(rows)
        + "</table>"
    )
    return HTMLResponse(_page("Stats", f"<div class='cards'>{card_html}</div>{table}"))


def _page(title: str, body: str) -> str:
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title} | Climate Risk RAG</title>
<script>
// Same Light/Dark choice the visitor picked on the main page.
try {{ const t = localStorage.getItem("theme"); if (t === "light" || t === "dark") document.documentElement.dataset.theme = t; }} catch {{}}
</script>
<style>
:root {{ color-scheme:light; --bg:#f6f7f4; --fg:#1c2320; --muted:#5d6a64; --card:#fff; --line:#dde2dd; --link:#1d6a57; }}
:root[data-theme="dark"] {{ color-scheme:dark; --bg:#121614; --fg:#e3e8e5; --muted:#9eaba5; --card:#1b211e; --line:#313a35; --link:#86d3be; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ color-scheme:dark; --bg:#121614; --fg:#e3e8e5; --muted:#9eaba5; --card:#1b211e; --line:#313a35; --link:#86d3be; }} }}
body {{ font-family: system-ui, sans-serif; background:var(--bg); color:var(--fg); margin:0 auto; max-width:960px; padding:24px 16px; }}
a {{ color:var(--link); text-underline-offset:2px; }} .muted {{ color:var(--muted); }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin:16px 0 24px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px; display:flex; flex-direction:column; gap:6px; }}
.card span {{ color:var(--muted); font-size:.85rem; }} .card b {{ font-size:1.2rem; }}
table {{ width:100%; border-collapse:collapse; font-size:.9rem; }} td, th {{ text-align:left; padding:8px 6px; border-bottom:1px solid var(--line); vertical-align:top; }}
</style></head><body><p><a href="/">&larr; Back to the assistant</a></p><h1>{title}</h1>{body}
<p class="muted">Questions asked on this demo are shown here publicly.</p></body></html>"""
