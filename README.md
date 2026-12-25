# Property search with RAG

Type "quiet 2 BHK in Powai under 80k" and get matching flats with a short, cited answer.

**The listings are synthetic** (400 generated rows), so results say nothing about real property.

## How it works
1. An LLM turns the sentence into filters (checked with Pydantic; rules are the fallback).
2. SQLite applies the hard filters with bound parameters.
3. Sentence embeddings rank what is left by the soft wishes.
4. The LLM answers from those listings only. Answers citing other IDs are rejected.

## Run
    python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
    pip install -r requirements-neural.txt
    cp .env.example .env                                  # add your API key
    python cli.py "quiet 2 BHK in Powai under 80k"
    uvicorn app.main:app --reload                         # then open /docs
    pytest -q

## Evaluate
    python -m eval.run --parser rules --embedder tfidf    # baseline
    python -m eval.run --parser rules --embedder neural
    python -m eval.run --parser llm --embedder neural

## Limits
Small synthetic dataset, 20 hand-written test queries, vectors held in memory, no auth or rate limiting.
