"""HTTP interface. Run with: uvicorn alfreds_intern.api:app --reload

Like the core, the API is stateless: the client sends the whole conversation
with every request. It also serves the frontend at "/".
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .core import Intern, LLMError

def _find_frontend() -> Path:
    """Locally the package sits in src/, two levels below the project root. When it's
    installed as a package (as on Vercel), fall back to the working directory."""
    for root in (Path(__file__).resolve().parents[2], Path.cwd()):
        if (root / "frontend" / "index.html").exists():
            return root / "frontend"
    raise RuntimeError("Can't find the frontend/ folder")


FRONTEND_DIR = _find_frontend()

app = FastAPI(title="Alfred's Intern")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")  # e.g. /static/alfred.jpg


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


class ChatResponse(BaseModel):
    reply: str
    input_tokens: int
    output_tokens: int


@lru_cache
def get_intern() -> Intern:
    return Intern()  # created on first request, then reused


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> FileResponse:
    # Browsers also ask for /favicon.ico on their own, whatever the page says.
    return FileResponse(FRONTEND_DIR / "favicon.png")


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    # A plain `def` (not async): FastAPI runs it in a thread pool,
    # so the blocking SDK call doesn't freeze the server.
    try:
        reply = get_intern().reply([m.model_dump() for m in request.messages])
    except LLMError as err:
        raise HTTPException(status_code=502, detail=f"LLM error: {err}")
    return ChatResponse(
        reply=reply.text,
        input_tokens=reply.input_tokens,
        output_tokens=reply.output_tokens,
    )
