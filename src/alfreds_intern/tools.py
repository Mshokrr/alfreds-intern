"""Tools the intern can call: plain Python functions plus a description for the model.

The model never runs code. It reads each tool's name, description and JSON-schema
parameters, and when it decides a tool would help, it asks us to call it. We run the
function and send the result back as text (JSON). The descriptions are prompts:
they decide when, and how well, the model uses each tool.

Data lives in SQLite: one file, no server.
"""

import json
import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS flashcards (
    id INTEGER PRIMARY KEY,
    front TEXT NOT NULL,
    back TEXT NOT NULL,
    topic TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS quiz_results (
    id INTEGER PRIMARY KEY,
    topic TEXT NOT NULL,
    correct INTEGER NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def db_path() -> str:
    if os.getenv("ALFRED_DB"):
        return os.environ["ALFRED_DB"]
    if os.getenv("VERCEL"):
        return "/tmp/alfred.db"  # Vercel's disk is read-only except /tmp, which gets wiped
    return "alfred.db"


@contextmanager
def _db() -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path())
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA)  # creates the tables the first time
        yield conn
        conn.commit()
    finally:
        conn.close()


def _topic(topic: str) -> str:
    return topic.strip().lower()


# --- the tools: ordinary functions that return JSON-friendly dicts ---------------------

def save_flashcard(front: str, back: str, topic: str) -> dict:
    with _db() as db:
        cur = db.execute(
            "INSERT INTO flashcards (front, back, topic) VALUES (?, ?, ?)",
            (front.strip(), back.strip(), _topic(topic)),
        )
    return {"saved": True, "id": cur.lastrowid, "topic": _topic(topic)}


def list_flashcards(topic: str | None = None, limit: int = 20) -> dict:
    limit = max(1, min(int(limit), 50))
    with _db() as db:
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
    with _db() as db:
        db.execute("INSERT INTO quiz_results (topic, correct) VALUES (?, ?)", (_topic(topic), int(bool(correct))))
        row = db.execute(
            "SELECT COUNT(*) AS attempts, SUM(correct) AS right FROM quiz_results WHERE topic = ?",
            (_topic(topic),),
        ).fetchone()
    return {
        "recorded": True,
        "topic": _topic(topic),
        "attempts": row["attempts"],
        "accuracy": round(row["right"] / row["attempts"], 2),
    }


def get_weak_topics(limit: int = 3) -> dict:
    limit = max(1, min(int(limit), 10))
    with _db() as db:
        rows = db.execute(
            """SELECT topic, COUNT(*) AS attempts, SUM(correct) AS correct,
                      ROUND(1.0 * SUM(correct) / COUNT(*), 2) AS accuracy
               FROM quiz_results GROUP BY topic
               ORDER BY accuracy ASC, attempts DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    if not rows:
        return {"topics": [], "note": "No quiz results recorded yet."}
    return {"topics": [dict(r) for r in rows]}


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
