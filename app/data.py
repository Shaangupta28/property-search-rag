"""Synthetic rental listings. Not real data and not from any property site."""
import json
import random
import sqlite3

LOCALITIES = {  # name: typical 1BHK monthly rent in rupees
    "Andheri West": 38000, "Andheri East": 32000, "Bandra West": 62000, "Powai": 42000,
    "Goregaon East": 30000, "Malad West": 28000, "Thane West": 20000, "Chembur": 33000,
    "Borivali West": 26000, "Lower Parel": 58000, "Vashi": 21000, "Mulund West": 27000,
}

# Each tag has several phrasings, so keyword matching alone cannot find all of them.
TAGS = {
    "near_metro": ["a 5 minute walk from the metro station", "metro is just around the corner",
                   "easy commute with the metro close by"],
    "quiet": ["on a quiet residential lane", "peaceful, away from traffic noise",
              "calm surroundings with very little road noise"],
    "pet_friendly": ["pets are welcome", "owner is happy to have dogs and cats", "pet friendly society"],
    "sunlight": ["gets plenty of morning sunlight", "bright, airy rooms with large windows",
                 "east facing and full of natural light"],
    "gym": ["society has a gym", "fitness centre inside the building", "residents can use the workout room"],
    "work_from_home": ["has a study nook with fibre internet", "extra corner that works as a home office",
                       "good for remote work with fast broadband already set up"],
    "family": ["close to good schools and a park", "children's play area and schools nearby",
               "popular with families, garden downstairs"],
    "sea_view": ["balcony looks out to the sea", "sea facing living room", "you can see the water from the windows"],
}


def make_listings(n: int = 400, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(1, n + 1):
        locality = rng.choice(list(LOCALITIES))
        bhk = rng.choices([1, 2, 3], weights=[4, 4, 2])[0]
        rent = int(round(LOCALITIES[locality] * [1, 1.55, 2.3][bhk - 1] * rng.uniform(0.8, 1.25), -2))
        furnishing = rng.choice(["unfurnished", "semi-furnished", "furnished"])
        tags = sorted(rng.sample(list(TAGS), rng.randint(1, 3)))
        phrases = [rng.choice(TAGS[t]) for t in tags]
        description = (f"{bhk} BHK {furnishing} flat in {locality}. " +
                       ". ".join(p[0].upper() + p[1:] for p in phrases) + ".")
        rows.append({"id": i, "locality": locality, "bhk": bhk, "rent": rent,
                     "furnishing": furnishing, "tags": tags, "description": description})
    return rows


def build_db(path: str = ":memory:", rows: list[dict] | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("DROP TABLE IF EXISTS listings")
    conn.execute("CREATE TABLE listings (id INTEGER PRIMARY KEY, locality TEXT, bhk INTEGER, "
                 "rent INTEGER, furnishing TEXT, tags TEXT, description TEXT)")
    conn.executemany(
        "INSERT INTO listings VALUES (:id,:locality,:bhk,:rent,:furnishing,:tags,:description)",
        [{**r, "tags": json.dumps(r["tags"])} for r in (rows or make_listings())])
    conn.execute("CREATE INDEX idx_filters ON listings (locality, bhk, rent)")
    conn.commit()
    return conn
