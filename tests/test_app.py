import json

import httpx
from fastapi.testclient import TestClient

from app.data import build_db, make_listings
from app.embed import TfidfEmbedder
from app.filters import Filters, llm_parse, rule_parse
from app.llm import LLM
from app.main import app, get_engine
from app.pipeline import SearchEngine


def fake_llm(*replies):
    queue = list(replies)

    def handler(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": queue.pop(0)}}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
    return LLM("test", transport=httpx.MockTransport(handler))


def engine(llm=None, rows=None):
    return SearchEngine(build_db(rows=rows), TfidfEmbedder(), llm)


def test_data_is_reproducible():
    assert make_listings(20) == make_listings(20)


def test_rule_parse():
    f = rule_parse("2 BHK in Powai under 80k")
    assert (f.locality, f.bhk, f.max_rent) == ("Powai", 2, 80000)


def test_results_respect_filters():
    out = engine().search("quiet 2 BHK in Powai under 80k")
    assert out["results"]
    assert all(r["locality"] == "Powai" and r["bhk"] == 2 and r["rent"] <= 80000 for r in out["results"])


def test_budget_is_never_relaxed():
    out = engine().search("3 BHK in Bandra West under 5000")
    assert out["results"] == []


def test_bad_llm_output_falls_back_to_rules():
    for reply in ("not json", '{"bhk": 99}', '{"locality": "Atlantis"}', "[1]"):
        filters, used_llm = llm_parse("1 BHK in Vashi", fake_llm(reply))
        assert not used_llm and filters.locality == "Vashi"


def test_answer_citing_unknown_listing_is_rejected():
    llm = fake_llm(json.dumps(Filters(bhk=2).model_dump()), "Take [99999], it is great.")
    out = engine(llm).search("2 bhk")
    assert "99999" not in out["answer"] and out["answer"].startswith("Top matches")
    assert llm.calls == 2 and llm.prompt_tokens == 20


def test_sql_injection_text_is_just_text():
    e = engine()
    e.search("1 bhk'; DROP TABLE listings; --")
    assert e.conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0] == 400


def test_api():
    app.dependency_overrides[get_engine] = lambda: engine()
    client = TestClient(app)
    assert client.post("/search", json={"query": "1 bhk in Powai"}).status_code == 200
    assert client.post("/search", json={"query": ""}).status_code == 422
    app.dependency_overrides.clear()


def test_word_max_followed_by_comma_does_not_crash():
    assert rule_parse("1 bhk, 40k max, somewhere I can exercise").max_rent is None
