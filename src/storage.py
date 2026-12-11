"""Shared feedback storage for TransplantLens.

Uses hosted PostgreSQL (e.g. Supabase or Neon) when ``DATABASE_URL`` is
configured, and falls back to a local gitignored SQLite file (``data/app.db``)
for local development. Search history and saved papers intentionally live only
in ``st.session_state`` so visitors never see each other's sessions.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "app.db"
ENV_FILES = (PROJECT_ROOT / ".env.local", PROJECT_ROOT / ".env")

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    session_id TEXT NOT NULL,
    query TEXT NOT NULL,
    organ TEXT,
    pmid TEXT NOT NULL,
    sentence TEXT NOT NULL,
    rating INTEGER NOT NULL,
    UNIQUE (session_id, query, pmid, sentence)
);
"""

POSTGRES_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL,
    session_id TEXT NOT NULL,
    query TEXT NOT NULL,
    organ TEXT,
    pmid TEXT NOT NULL,
    sentence TEXT NOT NULL,
    rating SMALLINT NOT NULL,
    UNIQUE (session_id, query, pmid, sentence)
);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_env_var(name: str) -> str:
    """Read a key from .env.local / .env without mutating os.environ or logging values."""
    for env_path in ENV_FILES:
        if not env_path.exists():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                key, _, value = line.partition("=")
                if key.strip() == name:
                    return value.strip().strip('"').strip("'")
        except OSError:
            continue
    return ""


def get_database_url(database_url: str | None = None) -> str | None:
    """Return configured Postgres connection string, or None for local SQLite."""
    url = (database_url or os.environ.get("DATABASE_URL") or _read_env_var("DATABASE_URL")).strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    return url or None


def using_postgres(database_url: str | None = None) -> bool:
    return get_database_url(database_url) is not None


def _connect_sqlite(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _connect_postgres(dsn: str):
    import psycopg

    return psycopg.connect(dsn, connect_timeout=5)


def init_feedback_db(
    database_url: str | None = None,
    sqlite_path: Path = DB_PATH,
) -> None:
    """Create the feedback table if it does not already exist."""
    dsn = get_database_url(database_url)
    if dsn:
        with _connect_postgres(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(POSTGRES_SCHEMA)
            conn.commit()
        return

    with closing(_connect_sqlite(sqlite_path)) as conn, conn:
        conn.executescript(SQLITE_SCHEMA)


def save_feedback(
    session_id: str,
    query: str,
    organ: str | None,
    pmid: str,
    sentence: str,
    rating: int,
    database_url: str | None = None,
    sqlite_path: Path = DB_PATH,
) -> None:
    """Insert or update a visitor's rating (1 or -1) for an evidence sentence."""
    if rating not in (-1, 1):
        raise ValueError("rating must be 1 or -1")

    now = _now_iso()
    dsn = get_database_url(database_url)
    if dsn:
        with _connect_postgres(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(POSTGRES_SCHEMA)
                cur.execute(
                    """
                    INSERT INTO feedback (created_at, session_id, query, organ, pmid, sentence, rating)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (session_id, query, pmid, sentence) DO UPDATE SET
                        rating = EXCLUDED.rating,
                        created_at = EXCLUDED.created_at,
                        organ = EXCLUDED.organ
                    """,
                    (now, session_id, query, organ, str(pmid), sentence, int(rating)),
                )
            conn.commit()
        return

    with closing(_connect_sqlite(sqlite_path)) as conn, conn:
        conn.executescript(SQLITE_SCHEMA)
        conn.execute(
            """
            INSERT INTO feedback (created_at, session_id, query, organ, pmid, sentence, rating)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id, query, pmid, sentence) DO UPDATE SET
                rating = excluded.rating,
                created_at = excluded.created_at,
                organ = excluded.organ
            """,
            (now, session_id, query, organ, str(pmid), sentence, int(rating)),
        )


def get_session_feedback(
    session_id: str,
    query: str,
    database_url: str | None = None,
    sqlite_path: Path = DB_PATH,
) -> dict[tuple[str, str], int]:
    """Return {(pmid, sentence): rating} for one visitor session and query."""
    dsn = get_database_url(database_url)
    if dsn:
        with _connect_postgres(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(POSTGRES_SCHEMA)
                cur.execute(
                    "SELECT pmid, sentence, rating FROM feedback WHERE session_id = %s AND query = %s",
                    (session_id, query),
                )
                rows = cur.fetchall()
        return {(r[0], r[1]): int(r[2]) for r in rows}

    if not sqlite_path.exists():
        return {}
    with closing(_connect_sqlite(sqlite_path)) as conn:
        conn.executescript(SQLITE_SCHEMA)
        rows = conn.execute(
            "SELECT pmid, sentence, rating FROM feedback WHERE session_id = ? AND query = ?",
            (session_id, query),
        ).fetchall()
    return {(r["pmid"], r["sentence"]): int(r["rating"]) for r in rows}


def get_feedback_summary(
    database_url: str | None = None,
    sqlite_path: Path = DB_PATH,
) -> dict[str, int]:
    """Return aggregate helpful/not-helpful counts across all visitors."""
    dsn = get_database_url(database_url)
    if dsn:
        with _connect_postgres(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(POSTGRES_SCHEMA)
                cur.execute(
                    "SELECT "
                    "COALESCE(SUM(CASE WHEN rating = 1 THEN 1 ELSE 0 END), 0), "
                    "COALESCE(SUM(CASE WHEN rating = -1 THEN 1 ELSE 0 END), 0) "
                    "FROM feedback"
                )
                row = cur.fetchone()
        return {"helpful": int(row[0] or 0), "not_helpful": int(row[1] or 0)}

    if not sqlite_path.exists():
        return {"helpful": 0, "not_helpful": 0}
    with closing(_connect_sqlite(sqlite_path)) as conn:
        conn.executescript(SQLITE_SCHEMA)
        row = conn.execute(
            "SELECT "
            "COALESCE(SUM(CASE WHEN rating = 1 THEN 1 ELSE 0 END), 0) AS helpful, "
            "COALESCE(SUM(CASE WHEN rating = -1 THEN 1 ELSE 0 END), 0) AS not_helpful "
            "FROM feedback"
        ).fetchone()
    return {"helpful": int(row["helpful"] or 0), "not_helpful": int(row["not_helpful"] or 0)}
