"""Turn a sentence into structured filters, with an LLM or with plain rules."""
import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from .data import LOCALITIES


class Filters(BaseModel):
    locality: str | None = None
    bhk: int | None = Field(default=None, ge=1, le=5)
    max_rent: int | None = Field(default=None, gt=0)
    furnishing: Literal["unfurnished", "semi-furnished", "furnished"] | None = None
    preferences: str = ""  # soft wishes, ranked by meaning rather than filtered


PROMPT = f"""Extract rental search filters from the user's sentence.
Reply with one JSON object with exactly these keys:
locality (one of {list(LOCALITIES)} or null),
bhk (integer or null),
max_rent (monthly rupees as an integer, or null; "40k" is 40000, "1.2 lakh" is 120000),
furnishing ("unfurnished", "semi-furnished", "furnished" or null),
preferences (string: any other wishes such as quiet or near metro, else "").
Use null for anything the user did not say. Never guess."""


def rule_parse(query: str) -> Filters:
    """Baseline without an LLM. It only understands fairly literal phrasing."""
    q = query.lower()
    locality = next((name for name in LOCALITIES if name.lower() in q), None)
    bhk = re.search(r"(\d)\s*-?\s*bhk", q)
    rent = re.search(r"(?:under|below|within|max|upto|up to)\s*(?:rs\.?|₹)?\s*(\d[\d,.]*)\s*(k|lakh)?", q)
    max_rent = None
    if rent:
        number = float(rent.group(1).replace(",", "").rstrip("."))
        max_rent = int(number * {"k": 1000, "lakh": 100000, None: 1}[rent.group(2)])
    furnishing = next((f for f in ("unfurnished", "semi-furnished", "furnished") if f in q), None)
    return Filters(locality=locality, bhk=int(bhk.group(1)) if bhk else None,
                   max_rent=max_rent, furnishing=furnishing, preferences=query)


def llm_parse(query: str, llm) -> tuple[Filters, bool]:
    """Returns (filters, used_llm). Falls back to rules if the model fails or returns junk."""
    try:
        data = llm.chat_json(PROMPT, query)
        filters = Filters.model_validate(data)
        if filters.locality is not None and filters.locality not in LOCALITIES:
            raise ValueError("unknown locality")
        return filters, True
    except (ValidationError, ValueError, TypeError, KeyError, RuntimeError):
        return rule_parse(query), False
