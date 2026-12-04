"""Check that DATABASE_URL works: create the tables, write, read, clean up.

    python -m scripts.check_db
    DATABASE_URL=postgresql://... python -m scripts.check_db   # check the production database

Run it once after creating the Neon/Supabase database and before deploying.
It leaves nothing behind except the (empty) tables.
"""

from app import db
from app.config import get_settings, utf8_console


def main() -> None:
    utf8_console()
    url = get_settings().database_url
    kind = "Postgres" if db.get_db().postgres else "SQLite"
    print(f"Database: {kind} ({url.split('@')[-1]})")  # never print the password part

    qid = db.log_question("check-db", "connection test", {"region": "global"}, 1234, 5, "test-model", cached=False)
    print(f"  insert question: ok (id {qid})")
    assert db.log_feedback(qid, 1), "feedback insert failed"
    print("  insert feedback: ok")
    db.cache_put("check-db", {"answer": "test"})
    assert db.cache_get("check-db") == {"answer": "test"}, "cache read failed"
    print("  answer cache:    ok")
    assert db.recent_requests("check-db", hours=1) >= 1, "rate-limit count failed"
    print("  rate-limit count: ok")
    assert db.stats()["total"] >= 1, "stats failed"
    print("  stats:           ok")

    d = db.get_db()
    d.run("DELETE FROM feedback WHERE question_id = ?", (qid,))
    d.run("DELETE FROM questions WHERE ip_hash = ?", ("check-db",))
    d.run("DELETE FROM answer_cache WHERE key = ?", ("check-db",))
    print("  cleaned up test rows. All good.")


if __name__ == "__main__":
    main()
