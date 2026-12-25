"""Measure accuracy, latency and token cost. Run: python -m eval.run --help"""
import argparse
import json
import statistics
from pathlib import Path

from dotenv import load_dotenv

from app.data import build_db
from app.embed import get_embedder
from app.llm import LLM
from app.pipeline import SearchEngine

FIELDS = ("locality", "bhk", "max_rent", "furnishing")


def evaluate(engine: SearchEngine, cases: list[dict], answer: bool = False) -> dict:
    correct = dict.fromkeys(FIELDS, 0)
    exact, fallbacks, precision, latency, misses = 0, 0, [], [], []
    for case in cases:
        out = engine.search(case["query"], k=5, answer=answer)
        latency.append(out["latency_ms"])
        if engine.llm and not out["used_llm"]:
            fallbacks += 1
        right = [out["filters"][f] == case["filters"].get(f) for f in FIELDS]
        for field, ok in zip(FIELDS, right):
            correct[field] += ok
        exact += all(right)
        if not all(right):
            misses.append({"query": case["query"], "got": out["filters"]})
        if case.get("tag"):  # precision@5: how many of the top results really have the wish
            hits = [case["tag"] in r["tags"] for r in out["results"]]
            precision.append(sum(hits) / len(hits) if hits else 0.0)
    n = len(cases)
    report = {
        "cases": n,
        "embedder": engine.embedder.name,
        "parser": engine.llm.model if engine.llm else "rules",
        "field_accuracy": {f: round(c / n, 3) for f, c in correct.items()},
        "all_filters_correct": round(exact / n, 3),
        "precision_at_5": round(statistics.mean(precision), 3) if precision else None,
        "latency_ms_p50": round(statistics.median(latency), 1),
        "latency_ms_p95": round(sorted(latency)[max(0, int(0.95 * n + 0.999) - 1)], 1),
        "llm_fallbacks": fallbacks,
        "misses": misses,
    }
    if engine.llm:
        report["llm_calls"] = engine.llm.calls
        report["prompt_tokens"] = engine.llm.prompt_tokens
        report["completion_tokens"] = engine.llm.completion_tokens
    return report


def main():
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--parser", choices=["rules", "llm"], default="rules")
    p.add_argument("--embedder", choices=["neural", "tfidf"], default="neural")
    p.add_argument("--answer", action="store_true", help="also generate answers (more LLM calls)")
    args = p.parse_args()
    llm = None
    if args.parser == "llm":
        llm = LLM.from_env()
        if llm is None:
            raise SystemExit("Set LLM_API_KEY first (see .env.example).")
    cases = json.loads(Path(__file__).with_name("queries.json").read_text(encoding="utf-8"))
    engine = SearchEngine(build_db(), get_embedder(args.embedder), llm)
    print(json.dumps(evaluate(engine, cases, args.answer), indent=2))


if __name__ == "__main__":
    main()
