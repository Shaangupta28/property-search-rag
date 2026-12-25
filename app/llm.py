"""Small client for any OpenAI-compatible chat API (Groq by default)."""
import json
import os
import time

import httpx

DEFAULT_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"


class LLM:
    def __init__(self, api_key: str, base_url: str = DEFAULT_URL, model: str = DEFAULT_MODEL,
                 min_gap: float = 0.0, transport: httpx.BaseTransport | None = None):
        self.model = model
        self.min_gap = min_gap  # seconds between calls, to stay under free-tier limits
        self._last = 0.0
        self.calls = self.prompt_tokens = self.completion_tokens = 0
        self.seconds = 0.0
        self._http = httpx.Client(base_url=base_url, timeout=30, transport=transport,
                                  headers={"Authorization": f"Bearer {api_key}"})

    @classmethod
    def from_env(cls) -> "LLM | None":
        key = os.getenv("LLM_API_KEY")
        if not key:
            return None
        return cls(key, os.getenv("LLM_BASE_URL", DEFAULT_URL), os.getenv("LLM_MODEL", DEFAULT_MODEL),
                   float(os.getenv("LLM_MIN_GAP", "0")))

    def chat(self, system: str, user: str, json_mode: bool = False) -> str:
        body = {"model": self.model, "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        time.sleep(max(0.0, self._last + self.min_gap - time.monotonic()))
        start = time.monotonic()
        try:
            response = self._http.post("/chat/completions", json=body)
            response.raise_for_status()
            data = response.json()
            text = data["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise RuntimeError(f"LLM call failed: {exc}") from exc
        finally:
            self._last = time.monotonic()
        self.seconds += self._last - start
        self.calls += 1
        usage = data.get("usage") or {}
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        return text or ""

    def chat_json(self, system: str, user: str) -> dict:
        data = json.loads(self.chat(system, user, json_mode=True))
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data
