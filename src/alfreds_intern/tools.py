"""Tools the intern can call: plain Python functions plus a description for the model.

The model never runs code. It reads each tool's name, description and JSON-schema
parameters, and when it decides a tool would help, it asks us to call it. We run the
function and send the result back as text (JSON). The descriptions are prompts:
they decide when, and how well, the model uses each tool.

Data lives in the database from db.py: SQLite locally, or Postgres (Neon) if DATABASE_URL is set.
"""

import importlib.util
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .db import connect, sqlite_path


def db_path() -> str:
    """Kept for older imports; see db.py."""
    return sqlite_path()


def _topic(topic: str) -> str:
    return topic.strip().lower()


# --- the tools: ordinary functions that return JSON-friendly dicts ---------------------

def save_flashcard(front: str, back: str, topic: str) -> dict:
    with connect() as db:
        row = db.execute(
            "INSERT INTO flashcards (front, back, topic) VALUES (?, ?, ?) RETURNING id",
            (front.strip(), back.strip(), _topic(topic)),
        ).fetchone()
    return {"saved": True, "id": row["id"], "topic": _topic(topic)}


def list_flashcards(topic: str | None = None, limit: int = 20) -> dict:
    limit = max(1, min(int(limit), 50))
    with connect() as db:
        if topic:
            rows = db.execute(
                "SELECT id, front, back, topic FROM flashcards WHERE topic = ? ORDER BY id DESC LIMIT ?",
                (_topic(topic), limit),
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT id, front, back, topic FROM flashcards ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
    return {"count": len(rows), "cards": [dict(r) for r in rows]}


def record_quiz_result(topic: str, correct: bool) -> dict:
    with connect() as db:
        db.execute("INSERT INTO quiz_results (topic, correct) VALUES (?, ?)", (_topic(topic), int(bool(correct))))
        row = db.execute(
            "SELECT COUNT(*) AS attempts, SUM(correct) AS n_right FROM quiz_results WHERE topic = ?",
            (_topic(topic),),
        ).fetchone()
    return {
        "recorded": True,
        "topic": _topic(topic),
        "attempts": row["attempts"],
        "accuracy": round(row["n_right"] / row["attempts"], 2),
    }


def get_weak_topics(limit: int = 3) -> dict:
    limit = max(1, min(int(limit), 10))
    with connect() as db:
        rows = db.execute(
            """SELECT topic, COUNT(*) AS attempts, SUM(correct) AS correct,
                      ROUND(1.0 * SUM(correct) / COUNT(*), 2) AS accuracy
               FROM quiz_results GROUP BY topic
               ORDER BY accuracy ASC, attempts DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    if not rows:
        return {"topics": [], "note": "No quiz results recorded yet."}
    # Postgres returns ROUND() as a Decimal, which JSON can't encode: convert to float.
    return {"topics": [{**dict(r), "accuracy": float(r["accuracy"])} for r in rows]}


def search_my_notes(query: str, k: int = 5) -> dict:
    """RAG: the green part of the diagram. Embed the query, return the closest note chunks."""
    from .embeddings import get_embedder
    from .rag import search_notes, status

    if status()["chunks"] == 0:  # check before loading the embedding model
        return {"results": [], "note": "The notes index is empty. The learner can add notes to .alfred-notes/ and run: alfred-index build"}
    hits = search_notes(query, get_embedder(), max(1, min(int(k), 8)))
    return {
        "results": [
            {
                "source": Path(h.path).name + (f" > {h.heading}" if h.heading else ""),
                "score": round(h.score, 2),
                "text": h.text,
            }
            for h in hits
        ]
    }


# RAG needs fastembed + numpy. If they're missing (or ALFRED_RAG=off), the tool isn't
# offered at all, so the model never tries to call it.
RAG_AVAILABLE = (
    importlib.util.find_spec("fastembed") is not None
    and importlib.util.find_spec("numpy") is not None
    and os.getenv("ALFRED_RAG", "on").strip().lower() not in {"off", "false", "0", "no"}
)


# --- how the model sees them -------------------------------------------------------------

@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema for the arguments
    func: Callable[..., dict]

    def spec(self) -> dict:
        """Provider-neutral description; each adapter in providers.py reformats it."""
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


TOPIC = {
    "type": "string",
    "description": "A short lowercase topic label such as 'tcp', 'dns' or 'kubernetes services'. Reuse existing labels where you can.",
}

TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(
            "save_flashcard",
            "Save a flashcard for the learner to review later. Use it when the learner asks for a "
            "flashcard, or agrees to one you offered. Keep the front one short question and the back "
            "a short, correct answer.",
            {
                "type": "object",
                "properties": {
                    "front": {"type": "string", "description": "The question side: one short question."},
                    "back": {"type": "string", "description": "The answer side: one or two sentences."},
                    "topic": TOPIC,
                },
                "required": ["front", "back", "topic"],
            },
            save_flashcard,
        ),
        Tool(
            "list_flashcards",
            "List the learner's saved flashcards, newest first. Use it when they ask what cards they "
            "have, or to quiz them from their own cards. Never claim a card exists without listing it.",
            {
                "type": "object",
                "properties": {
                    "topic": {**TOPIC, "description": "Only cards with this topic. Leave it out for all topics."},
                    "limit": {"type": "integer", "description": "How many cards, 1 to 50. Default 20."},
                },
            },
            list_flashcards,
        ),
        Tool(
            "record_quiz_result",
            "Record whether the learner answered a quiz question correctly. Call it once for each "
            "answer, after you've judged it, for questions you asked as a quiz.",
            {
                "type": "object",
                "properties": {
                    "topic": TOPIC,
                    "correct": {"type": "boolean", "description": "True if the answer was correct."},
                },
                "required": ["topic", "correct"],
            },
            record_quiz_result,
        ),
        Tool(
            "get_weak_topics",
            "Get the topics the learner scores worst on, from their recorded quiz results. Use it to "
            "decide what to quiz them on, or when they ask what they should review.",
            {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "How many topics, 1 to 10. Default 3."},
                },
            },
            get_weak_topics,
        ),
    ]
}

if RAG_AVAILABLE:
    TOOLS["search_notes"] = Tool(
        "search_notes",
        "Search the learner's own study notes by meaning (not by keywords). Use it whenever a "
        "question might be covered by their notes, when they mention 'my notes', or before quizzing "
        "them on a topic they've written about. Results include the source file and section and a "
        "relevance score; low scores (below about 0.5) usually mean nothing relevant was found.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, phrased as a question or topic."},
                "k": {"type": "integer", "description": "How many chunks to return, 1 to 8. Default 5."},
            },
            "required": ["query"],
        },
        search_my_notes,
    )

TOOL_SPECS = [t.spec() for t in TOOLS.values()]


def run_tool(name: str, arguments: dict[str, Any]) -> str:
    """Run a tool the model asked for. Errors go back to the model as text, never crash the app,
    so the model can see what went wrong and try again."""
    tool = TOOLS.get(name)
    if tool is None:
        result: dict = {"error": f"Unknown tool '{name}'. Available: {', '.join(TOOLS)}"}
    else:
        try:
            result = tool.func(**arguments)
        except TypeError as err:  # missing or unexpected arguments
            result = {"error": f"Bad arguments for {name}: {err}"}
        except Exception as err:  # noqa: BLE001 - report anything else to the model
            result = {"error": f"{name} failed: {err}"}
    return json.dumps(result)
