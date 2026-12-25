import sys

from app.main import get_engine

if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "quiet 2 BHK in Powai under 80k"
    out = get_engine().search(query)
    print("Filters:", out["filters"], "| LLM used:", out["used_llm"])
    for r in out["results"]:
        print(f"  [{r['id']}] Rs {r['rent']:>7} {r['description']}")
    print("\n" + out["answer"])
