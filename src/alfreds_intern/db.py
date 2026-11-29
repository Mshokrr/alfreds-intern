"""One small database layer for the whole app.

  - No DATABASE_URL: SQLite, a single file on your machine (alfred.db).
  - DATABASE_URL set (e.g. Neon): Postgres, shared by your Mac and the deployed app.

The rest of the code writes SQL with ? placeholders and reads rows as row["column"];
this module smooths over the differences between the two databases. The vector
column is the one real difference: SQLite stores raw bytes and Python does the
math, while Postgres has pgvector and does the search itself (see rag.py).
"""

import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlparse

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS flashcards (
    id INTEGER PRIMARY KEY, front TEXT NOT NULL, back TEXT NOT NULL, topic TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS quiz_results (
    id INTEGER PRIMARY KEY, topic TEXT NOT NULL, correct INTEGER NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS note_files (path TEXT PRIMARY KEY, sha1 TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS note_chunks (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL, heading TEXT NOT NULL, position INTEGER NOT NULL,
    text TEXT NOT NULL, embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS note_chunks_path ON note_chunks (path);
CREATE TABLE IF NOT EXISTS note_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

POSTGRES_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS flashcards (
    id SERIAL PRIMARY KEY, front TEXT NOT NULL, back TEXT NOT NULL, topic TEXT NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS quiz_results (
    id SERIAL PRIMARY KEY, topic TEXT NOT NULL, correct INTEGER NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS note_files (path TEXT PRIMARY KEY, sha1 TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS note_chunks (
    id SERIAL PRIMARY KEY, path TEXT NOT NULL, heading TEXT NOT NULL, position INTEGER NOT NULL,
    text TEXT NOT NULL, embedding vector NOT NULL
);
CREATE INDEX IF NOT EXISTS note_chunks_path ON note_chunks (path);
CREATE TABLE IF NOT EXISTS note_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

_ready: set[str] = set()  # databases whose tables we've already created in this process


def database_url() -> str | None:
    return (os.getenv("DATABASE_URL") or "").strip() or None


def backend() -> str:
    return "postgres" if database_url() else "sqlite"


def sqlite_path() -> str:
    if os.getenv("ALFRED_DB"):
        return os.environ["ALFRED_DB"]
    if os.getenv("VERCEL"):
        return "/tmp/alfred.db"  # Vercel's disk is read-only except /tmp, which gets wiped
    return "alfred.db"


def describe() -> str:
    """Where the data lives, without leaking the password in the URL."""
    url = database_url()
    if not url:
        return f"sqlite: {sqlite_path()}"
    parsed = urlparse(url)
    return f"postgres: {parsed.hostname}{parsed.path}"


class DB:
    """A connection that takes ?-style SQL on both databases."""

    def __init__(self, conn: Any, kind: str) -> None:
        self.conn = conn
        self.kind = kind

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.kind == "postgres" else sql

    def execute(self, sql: str, params: Sequence[Any] = ()) -> Any:
        return self.conn.execute(self._sql(sql), params)

    def executemany(self, sql: str, rows: Sequence[Sequence[Any]]) -> None:
        if self.kind == "postgres":
            with self.conn.cursor() as cur:
                cur.executemany(self._sql(sql), rows)
        else:
            self.conn.executemany(sql, rows)


@contextmanager
def connect() -> Iterator[DB]:
    url = database_url()
    if url:
        import psycopg
        from psycopg.rows import dict_row

        # prepare_threshold=None: Neon's pooled connections don't support prepared statements.
        conn = psycopg.connect(url, row_factory=dict_row, prepare_threshold=None)
        kind, schema, key = "postgres", POSTGRES_SCHEMA, url
    else:
        conn = sqlite3.connect(sqlite_path())
        conn.row_factory = sqlite3.Row
        kind, schema, key = "sqlite", SQLITE_SCHEMA, sqlite_path()
    try:
        if key not in _ready:
            if kind == "postgres":
                conn.execute(schema)
            else:
                conn.executescript(schema)
            conn.commit()
            _ready.add(key)
        yield DB(conn, kind)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
