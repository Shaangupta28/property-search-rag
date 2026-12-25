from functools import lru_cache

from dotenv import load_dotenv
from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from .data import build_db
from .embed import get_embedder
from .llm import LLM
from .pipeline import SearchEngine

load_dotenv()
app = FastAPI(title="Property search with RAG")


class SearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=300)
    k: int = Field(default=5, ge=1, le=10)


@lru_cache
def get_engine() -> SearchEngine:
    return SearchEngine(build_db(), get_embedder(), LLM.from_env())


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search")
def search(req: SearchRequest, engine: SearchEngine = Depends(get_engine)):
    return engine.search(req.query, req.k)
