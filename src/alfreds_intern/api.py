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
    summary: str | None = None  # the running summary the client got last time


class ChatResponse(BaseModel):
    reply: str
    input_tokens: int
    output_tokens: int
    summary: str | None  # store this and send it back next time
    dropped: int         # drop this many of your oldest messages
    tools_used: list[str] = []  # names of the tools the intern called for this reply


class CompareRequest(BaseModel):
    texts: list[str]


class SearchRequest(BaseModel):
    query: str
    candidates: list[str]


def _embedder():
    """Imported lazily, so the model only loads when someone actually uses embeddings."""
    try:
        from .embeddings import EmbeddingsUnavailable, get_embedder
    except ImportError:
        raise HTTPException(status_code=503, detail="Embeddings aren't installed. Run: uv sync")
    try:
        return get_embedder()
    except EmbeddingsUnavailable as err:
        raise HTTPException(status_code=503, detail=str(err))


@lru_cache
def get_intern() -> Intern:
    return Intern()  # created on first request, then reused


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.post("/api/embeddings/compare", tags=["embeddings playground"])
def embeddings_compare(request: CompareRequest) -> dict:
    """Cosine similarity of every pair of texts (1.0 = same meaning)."""
    if len(request.texts) < 2:
        raise HTTPException(status_code=422, detail="Give at least two texts.")
    embedder = _embedder()  # first: it reports a missing install cleanly
    from .embeddings import similarity_matrix

    m = similarity_matrix(request.texts, embedder)
    pairs = [
        {"a": request.texts[i], "b": request.texts[j], "similarity": round(float(m[i, j]), 3)}
        for i in range(len(request.texts)) for j in range(i + 1, len(request.texts))
    ]
    return {"model": embedder.model_name, "pairs": sorted(pairs, key=lambda p: -p["similarity"])}


@app.post("/api/embeddings/search", tags=["embeddings playground"])
def embeddings_search(request: SearchRequest) -> dict:
    """Rank candidate texts by how close their meaning is to the query."""
    embedder = _embedder()  # first: it reports a missing install cleanly
    from .embeddings import search

    ranked = search(request.query, request.candidates, embedder)
    return {"model": embedder.model_name, "query": request.query,
            "results": [{"text": t, "score": round(s, 3)} for s, t in ranked]}


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> FileResponse:
    # Browsers also ask for /favicon.ico on their own, whatever the page says.
    return FileResponse(FRONTEND_DIR / "favicon.png")


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    # A plain `def` (not async): FastAPI runs it in a thread pool,
    # so the blocking SDK call doesn't freeze the server.
    try:
        turn = get_intern().reply([m.model_dump() for m in request.messages], request.summary)
    except LLMError as err:
        raise HTTPException(status_code=502, detail=f"LLM error: {err}")
    return ChatResponse(
        reply=turn.reply.text,
        input_tokens=turn.reply.input_tokens,
        output_tokens=turn.reply.output_tokens,
        summary=turn.summary,
        dropped=turn.dropped,
        tools_used=[use.name for use in turn.tools_used],
    )
