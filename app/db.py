"""Logging, feedback, rate limiting and the answer cache, in one small database.

DATABASE_URL picks the database:
- sqlite:///app.db           locally (no extra install, file is git-ignored)
- postgresql://user:pw@host  in production (free Neon or Supabase Postgres)

Why the rate limit and answer cache live here and not in memory: on Vercel
every request may land on a different short-lived instance, so memory is
neither shared nor kept. The database is the one place all instances see.

The same SQL runs on both databases. The only difference is the placeholder
style ("?" for SQLite, "%s" for Postgres), which run() converts.

A database problem must never break the chat itself: callers treat failures
here as "log a warning and carry on".
"""

import hashlib
import json
import logging
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from statistics import median

from app.config import get_settings

log = logging.getLogger(__name__)

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS questions (
        id {pk},
        ts TEXT NOT NULL,              -- UTC, ISO format; sorts correctly as text
        ip_hash TEXT NOT NULL,         -- salted hash, never the raw IP
        question TEXT NOT NULL,
        filters TEXT NOT NULL,         -- JSON
        latency_ms INTEGER,
        n_chunks INTEGER,
        model TEXT,
        cached INTEGER NOT NULL,       -- 1 if served from the answer cache
        error TEXT                     -- NULL when the request worked
    )""",
    """CREATE TABLE IF NOT EXISTS feedback (
        id {pk},
        ts TEXT NOT NULL,
        question_id INTEGER NOT NULL,
        rating INTEGER NOT NULL        -- +1 thumbs up, -1 thumbs down
    )""",
    """CREATE TABLE IF NOT EXISTS answer_cache (
        key TEXT PRIMARY KEY,
        ts TEXT NOT NULL,
        answer TEXT NOT NULL           -- the JSON returned to the browser
    )""",
    "CREATE INDEX IF NOT EXISTS questions_ip_ts ON questions (ip_hash, ts)",
]


def now() -> datetime:
    return datetime.now(timezone.utc)


def iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class Database:
    def __init__(self, url: str):
        self.url = url
        self.postgres = url.startswith(("postgres://", "postgresql://"))
        self.ready = False
        self.lock = threading.Lock()  # only for creating the tables once

    def connect(self):
        if self.postgres:
            # Imported here so local development doesn't need the driver.
            import psycopg

            return psycopg.connect(self.url, connect_timeout=5)
        path = self.url.removeprefix("sqlite:///")
        return sqlite3.connect(path, timeout=5)

    def run(self, sql: str, params: tuple = (), fetch: str | None = None):
        """Run one statement in its own short transaction.

        fetch: None, "one" or "all". One connection per call is fine at this
        scale, and it is what serverless functions want anyway.
        """
        self._ensure_tables()
        if self.postgres:
            sql = sql.replace("?", "%s")
        conn = self.connect()
        try:
            cur = conn.cursor()
            cur.execute(sql, params)
            rows = cur.fetchone() if fetch == "one" else cur.fetchall() if fetch == "all" else None
            conn.commit()
            return rows
        finally:
            conn.close()

    def _ensure_tables(self) -> None:
        if self.ready:
            return
        with self.lock:
            if self.ready:
                return
            pk = "BIGSERIAL PRIMARY KEY" if self.postgres else "INTEGER PRIMARY KEY AUTOINCREMENT"
            conn = self.connect()
            try:
                cur = conn.cursor()
                for statement in SCHEMA:
                    cur.execute(statement.format(pk=pk))
                conn.commit()
            finally:
                conn.close()
            self.ready = True


@lru_cache
def get_db() -> Database:
    return Database(get_settings().database_url)


# ---------------------------------------------------------------------------
# Helpers used by the API
# ---------------------------------------------------------------------------


def hash_ip(ip: str) -> str:
    """Store a salted hash, not the IP: enough to rate-limit, useless to anyone else."""
    salt = get_settings().ip_hash_salt
    return hashlib.sha256(f"{salt}:{ip}".encode()).hexdigest()[:16]


def log_question(
    ip_hash: str,
    question: str,
    filters: dict,
    latency_ms: int | None,
    n_chunks: int | None,
    model: str | None,
    cached: bool,
    error: str | None = None,
) -> int:
    """Record one /ask request and return its id (the thumbs up/down refer to it)."""
    row = get_db().run(
        "INSERT INTO questions (ts, ip_hash, question, filters, latency_ms, n_chunks, model, cached, error) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING id",
        (iso(now()), ip_hash, question, json.dumps(filters), latency_ms, n_chunks, model, int(cached), error),
        fetch="one",
    )
    return int(row[0])


def log_feedback(question_id: int, rating: int) -> bool:
    """Store a thumbs up (+1) or down (-1). False if the question doesn't exist."""
    db = get_db()
    if db.run("SELECT 1 FROM questions WHERE id = ?", (question_id,), fetch="one") is None:
        return False
    db.run("INSERT INTO feedback (ts, question_id, rating) VALUES (?, ?, ?)", (iso(now()), question_id, rating))
    return True


def recent_requests(ip_hash: str | None = None, hours: float = 1) -> int:
    """Requests that reached Gemini (not cache hits) in the last `hours`.

    With ip_hash: for one visitor (the per-IP limit). Without: for everyone
    (the daily cap that protects my free quota).
    """
    since = iso(now() - timedelta(hours=hours))
    sql = "SELECT COUNT(*) FROM questions WHERE cached = 0 AND ts >= ?"
    params: tuple = (since,)
    if ip_hash:
        sql += " AND ip_hash = ?"
        params += (ip_hash,)
    return int(get_db().run(sql, params, fetch="one")[0])


def cache_get(key: str, max_age_days: int = 30) -> dict | None:
    row = get_db().run(
        "SELECT answer FROM answer_cache WHERE key = ? AND ts >= ?",
        (key, iso(now() - timedelta(days=max_age_days))),
        fetch="one",
    )
    return json.loads(row[0]) if row else None


def cache_put(key: str, answer: dict) -> None:
    # ON CONFLICT works the same way in SQLite and Postgres.
    get_db().run(
        "INSERT INTO answer_cache (key, ts, answer) VALUES (?, ?, ?) "
        "ON CONFLICT (key) DO UPDATE SET ts = excluded.ts, answer = excluded.answer",
        (key, iso(now()), json.dumps(answer)),
    )


def stats(last: int = 20) -> dict:
    """Everything the /stats page shows."""
    db = get_db()
    total = int(db.run("SELECT COUNT(*) FROM questions", fetch="one")[0])
    errors = int(db.run("SELECT COUNT(*) FROM questions WHERE error IS NOT NULL", fetch="one")[0])
    cached = int(db.run("SELECT COUNT(*) FROM questions WHERE cached = 1", fetch="one")[0])
    latencies = [
        r[0]
        for r in db.run(
            "SELECT latency_ms FROM questions WHERE cached = 0 AND error IS NULL AND latency_ms IS NOT NULL",
            fetch="all",
        )
    ]
    ups = int(db.run("SELECT COUNT(*) FROM feedback WHERE rating > 0", fetch="one")[0])
    downs = int(db.run("SELECT COUNT(*) FROM feedback WHERE rating < 0", fetch="one")[0])
    recent = db.run(
        "SELECT q.ts, q.question, q.latency_ms, q.cached, q.error, "
        "(SELECT SUM(rating) FROM feedback f WHERE f.question_id = q.id) "
        "FROM questions q ORDER BY q.id DESC LIMIT ?",
        (last,),
        fetch="all",
    )
    return {
        "total": total,
        "errors": errors,
        "cached": cached,
        "median_latency_ms": round(median(latencies)) if latencies else None,
        "thumbs_up": ups,
        "thumbs_down": downs,
        "thumbs_up_rate": ups / (ups + downs) if ups + downs else None,
        "recent": [
            {"ts": r[0], "question": r[1], "latency_ms": r[2], "cached": bool(r[3]), "error": r[4], "feedback": r[5]}
            for r in recent
        ],
    }
