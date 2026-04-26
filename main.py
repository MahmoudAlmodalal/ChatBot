"""FastAPI app: serves the chat UI and exposes POST /ask."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import vector_store
from deep_seek_llm import ask_llm
from prompt import build_prompt

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Customer-Support RAG", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(4, ge=1, le=10)


class Source(BaseModel):
    title: str
    url: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "documents": vector_store.count()}


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest) -> AskResponse:
    chunks = vector_store.query(req.question, k=req.k)
    if not chunks:
        raise HTTPException(
            status_code=503,
            detail="Knowledge base is empty. Run `python scraper.py && python load_data.py` first.",
        )
    prompt = build_prompt(req.question, chunks)
    answer = await ask_llm(prompt)

    seen: set[str] = set()
    sources: list[Source] = []
    for c in chunks:
        url = c.get("url", "")
        if url and url not in seen:
            seen.add(url)
            sources.append(Source(title=c.get("title", "") or url, url=url))

    return AskResponse(answer=answer, sources=sources)
