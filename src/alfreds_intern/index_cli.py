"""Index your notes and search them by meaning. Run with: alfred-index --help

  alfred-index build                     embed every .md/.txt file in .alfred-notes/ (re-run after edits)
  alfred-index search "a question"       the chunks the intern would be given
  alfred-index status                    what's in the index
"""

import argparse
import os
import sys
import time
from pathlib import Path

try:
    from .embeddings import DEFAULT_MODEL, EmbeddingsUnavailable, get_embedder
    from .rag import build_index, notes_dir, search_notes, status
except ImportError:
    sys.exit("Embeddings aren't installed. Run: uv sync")


def main() -> None:
    parser = argparse.ArgumentParser(prog="alfred-index", description="Index your notes for the intern.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="embed the notes in .alfred-notes/ (incremental)")
    p = sub.add_parser("search", help="find the chunks closest to a question")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=5, help="how many chunks (default 5)")
    sub.add_parser("status", help="show what's indexed")
    args = parser.parse_args()

    try:
        if args.cmd == "build":
            folder = notes_dir()
            if not folder.is_dir():
                folder.mkdir(parents=True)
                sys.exit(f"Created {folder}. Put your .md / .txt notes in it, then run alfred-index build again.")
            start = time.perf_counter()
            print(f"Indexing {folder} (the very first run also downloads the model)...")
            r = build_index(get_embedder())
            print(
                f"\n{r.files} files: {r.new} new, {r.changed} changed, {r.unchanged} unchanged, "
                f"{r.removed} removed. {r.chunks_added} chunks embedded in {time.perf_counter() - start:.1f}s."
            )
        elif args.cmd == "search":
            hits = search_notes(args.query, get_embedder(), args.k)
            if not hits:
                sys.exit("The index is empty. Put notes in .alfred-notes/ and run: alfred-index build")
            print(f"Query: {args.query!r}\n")
            for i, h in enumerate(hits, 1):
                where = f"{Path(h.path).name}" + (f" > {h.heading}" if h.heading else "")
                snippet = " ".join(h.text.split())[:160]
                print(f"{i}. {h.score:.2f}  {where}\n   {snippet}{'…' if len(h.text) > 160 else ''}\n")
        elif args.cmd == "status":
            s = status()
            rows = {
                "database": s["database"],
                "notes folder": notes_dir(),
                "indexed with": s["model"] or "(nothing indexed yet: run alfred-index build)",
                "current model": os.getenv("ALFRED_EMBED_MODEL", DEFAULT_MODEL),
                "files": s["files"],
                "chunks": s["chunks"],
            }
            for label, value in rows.items():
                print(f"{label:>13}: {value}")
            if s["model"] and s["model"] != os.getenv("ALFRED_EMBED_MODEL", DEFAULT_MODEL):
                print("\nThe models differ: the next build will re-index everything.")
    except EmbeddingsUnavailable as err:
        sys.exit(str(err))
    except FileNotFoundError as err:
        sys.exit(str(err))
    except Exception as err:  # noqa: BLE001
        if type(err).__module__.startswith("psycopg"):  # Postgres connection or query problems
            from .db import describe
            sys.exit(f"Database error ({describe()}): {err}\nCheck DATABASE_URL in .env, and that the Neon project is running.")
        raise


if __name__ == "__main__":
    main()
