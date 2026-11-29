"""RAG, part 1: index your notes so they can be searched by meaning.

Indexing (run once, and again whenever your notes change):
    load files -> split into chunks -> embed each chunk -> store text + vector

Searching (every question):
    embed the query -> find the stored vectors closest to it -> return those chunks

Where the vectors live depends on db.py:
  - SQLite: vectors are stored as raw bytes; numpy compares the query with all of them.
  - Postgres + pgvector (Neon): vectors are a real column type, and the database does
    the search itself with the cosine-distance operator  <=>  (0 = same direction).

Your notes live in one folder, .alfred-notes/ in the project (git-ignored), and the
index always mirrors it exactly: re-indexing is incremental (each file's content hash is
stored, so unchanged files are skipped), and anything indexed that isn't in the folder
any more is removed.
"""

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import db as database
from .embeddings import Embedder

EXTENSIONS = (".md", ".markdown", ".txt", ".rst")
MAX_CHARS = 1500  # about 300 words: big enough to hold an idea, small enough to be specific
SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".obsidian"}
NOTES_FOLDER = ".alfred-notes"


def notes_dir() -> Path:
    """The one folder that gets indexed. ALFRED_NOTES_DIR overrides it."""
    if os.getenv("ALFRED_NOTES_DIR"):
        return Path(os.environ["ALFRED_NOTES_DIR"]).expanduser().resolve()
    project_root = Path(__file__).resolve().parents[2]  # src/alfreds_intern/rag.py -> project
    if (project_root / "pyproject.toml").exists():
        return project_root / NOTES_FOLDER
    return Path.cwd() / NOTES_FOLDER


@dataclass
class Chunk:
    heading: str
    text: str


@dataclass
class Hit:
    score: float
    path: str
    heading: str
    text: str


# --- chunking ------------------------------------------------------------------------------

def chunk_text(text: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    """Split on paragraphs, pack them into chunks of up to max_chars, and remember the
    most recent markdown heading so every chunk knows which section it came from.
    A new heading always starts a new chunk, so sections don't get mixed."""
    chunks: list[Chunk] = []
    heading, parts, size = "", [], 0

    def flush() -> None:
        nonlocal parts, size
        if parts:
            chunks.append(Chunk(heading, "\n\n".join(parts)))
        parts, size = [], 0

    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        match = re.match(r"^(#{1,6})\s+(.+)", para)
        if match:
            flush()
            heading = match.group(2).strip()
            para = para[match.end():].strip()  # text right under the heading, if any
            if not para:
                continue
        while len(para) > max_chars:  # one huge paragraph: cut it into pieces
            flush()
            chunks.append(Chunk(heading, para[:max_chars]))
            para = para[max_chars:]
        if size + len(para) > max_chars:
            flush()
        parts.append(para)
        size += len(para)
    flush()
    return chunks


def _files(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS and not (set(p.parts) & SKIP_DIRS)
    )


# --- how a vector is stored ----------------------------------------------------------------

def _to_db(vector: np.ndarray, kind: str):
    if kind == "postgres":
        return "[" + ",".join(f"{x:.7f}" for x in vector) + "]"  # pgvector's text format
    return vector.astype(np.float32).tobytes()


VECTOR_PARAM = {"postgres": "?::vector", "sqlite": "?"}


# --- indexing ------------------------------------------------------------------------------

@dataclass
class IndexReport:
    files: int = 0
    new: int = 0
    changed: int = 0
    unchanged: int = 0
    removed: int = 0
    chunks_added: int = 0


def build_index(embedder: Embedder, root: Path | None = None, progress=print) -> IndexReport:
    root = (root or notes_dir()).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Notes folder not found: {root}")
    report = IndexReport()
    with database.connect() as db:
        stored_model = db.execute("SELECT value FROM note_meta WHERE key = 'model'").fetchone()
        if stored_model and stored_model["value"] != embedder.model_name:
            # Vectors from different models live on different "maps": never mix them.
            progress(f"Embedding model changed ({stored_model['value']} -> {embedder.model_name}); re-indexing everything.")
            db.execute("DELETE FROM note_chunks")
            db.execute("DELETE FROM note_files")
        db.execute(
            "INSERT INTO note_meta (key, value) VALUES ('model', ?) "
            "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            (embedder.model_name,),
        )

        known = {r["path"]: r["sha1"] for r in db.execute("SELECT path, sha1 FROM note_files").fetchall()}
        seen = set()
        for file in _files(root):
            report.files += 1
            path = str(file)
            seen.add(path)
            text = file.read_text(encoding="utf-8", errors="replace")
            sha1 = hashlib.sha1(text.encode()).hexdigest()
            if known.get(path) == sha1:
                report.unchanged += 1
                continue
            if path in known:
                report.changed += 1
            else:
                report.new += 1

            chunks = chunk_text(text)
            db.execute("DELETE FROM note_chunks WHERE path = ?", (path,))
            if chunks:
                # Embed the heading with the text: "Retransmission" alone is less findable
                # than "TCP > Retransmission: ...".
                inputs = [f"{file.stem} > {c.heading}\n{c.text}" if c.heading else f"{file.stem}\n{c.text}" for c in chunks]
                vectors = embedder.embed_passages(inputs)
                db.executemany(
                    "INSERT INTO note_chunks (path, heading, position, text, embedding) "
                    f"VALUES (?, ?, ?, ?, {VECTOR_PARAM[db.kind]})",
                    [(path, c.heading, i, c.text, _to_db(v, db.kind)) for i, (c, v) in enumerate(zip(chunks, vectors))],
                )
            db.execute(
                "INSERT INTO note_files (path, sha1) VALUES (?, ?) "
                "ON CONFLICT (path) DO UPDATE SET sha1 = excluded.sha1",
                (path, sha1),
            )
            report.chunks_added += len(chunks)
            progress(f"  embedded {len(chunks):3d} chunks  {file.relative_to(root)}")

        # Anything indexed that isn't in the notes folder (deleted, or indexed from elsewhere
        # before): remove it, so the index always mirrors the folder exactly.
        for path in known:
            if path not in seen:
                db.execute("DELETE FROM note_chunks WHERE path = ?", (path,))
                db.execute("DELETE FROM note_files WHERE path = ?", (path,))
                report.removed += 1
    return report


# --- searching -----------------------------------------------------------------------------

def search_notes(query: str, embedder: Embedder, k: int = 5) -> list[Hit]:
    q = embedder.embed_query(query)
    with database.connect() as db:
        if db.kind == "postgres":
            # The database does the work: <=> is cosine distance, so 1 - distance = similarity.
            rows = db.execute(
                "SELECT path, heading, text, 1 - (embedding <=> ?::vector) AS score "
                "FROM note_chunks ORDER BY embedding <=> ?::vector LIMIT ?",
                (_to_db(q, "postgres"), _to_db(q, "postgres"), k),
            ).fetchall()
            return [Hit(float(r["score"]), r["path"], r["heading"], r["text"]) for r in rows]

        # SQLite: load every vector and do the math in Python (fine up to tens of thousands).
        rows = db.execute("SELECT path, heading, text, embedding FROM note_chunks").fetchall()
    if not rows:
        return []
    matrix = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    scores = matrix @ q.astype(np.float32)  # cosine: vectors are unit length
    best = np.argsort(-scores)[:k]
    return [Hit(float(scores[i]), rows[i]["path"], rows[i]["heading"], rows[i]["text"]) for i in best]


def status() -> dict:
    with database.connect() as db:
        model = db.execute("SELECT value FROM note_meta WHERE key = 'model'").fetchone()
        return {
            "database": database.describe(),
            "model": model["value"] if model else None,  # set by build_index; None = nothing indexed yet
            "files": db.execute("SELECT COUNT(*) AS n FROM note_files").fetchone()["n"],
            "chunks": db.execute("SELECT COUNT(*) AS n FROM note_chunks").fetchone()["n"],
        }
