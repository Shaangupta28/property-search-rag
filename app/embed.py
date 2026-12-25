"""Two ways to turn text into vectors: a neural model, or a TF-IDF fallback."""
import os
import re

import numpy as np


class TfidfEmbedder:
    """Word-overlap baseline. Needs no download, but does not understand synonyms."""
    name = "tfidf"

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        docs = [self._words(t) for t in texts]
        self.vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d}))}
        df = np.zeros(len(self.vocab))
        for d in docs:
            for w in set(d):
                df[self.vocab[w]] += 1
        self.idf = np.log((1 + len(docs)) / (1 + df)) + 1
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), len(self.vocab)))
        for row, text in enumerate(texts):
            for w in self._words(text):
                if w in self.vocab:
                    out[row, self.vocab[w]] += 1
        out *= self.idf
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)

    @staticmethod
    def _words(text: str) -> list[str]:
        return re.findall(r"[a-z]+", text.lower())


class NeuralEmbedder:
    """Sentence-transformers model. Downloads about 90 MB the first time."""
    name = "all-MiniLM-L6-v2"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def fit(self, texts: list[str]) -> "NeuralEmbedder":
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True)


def get_embedder(kind: str | None = None):
    kind = kind or os.getenv("EMBEDDER", "neural")
    if kind == "tfidf":
        return TfidfEmbedder()
    return NeuralEmbedder()
