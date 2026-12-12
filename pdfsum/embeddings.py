"""Gemini embeddings for retrieval, with the same interface as the local qa.Embedder.

Every embedder has a `key` naming the model and vector size ("gemini:gemini-embedding-2@768",
"local:BAAI/bge-small-en-v1.5"). Stored vectors carry that key, so a question is always
embedded by the same model as the passages it is compared with.

gemini-embedding-2 takes no task type: the task goes into the text, in the format Google
documents ("task: search result | query: ..." for questions, "title: ... | text: ..." for
passages). gemini-embedding-001 takes RETRIEVAL_QUERY / RETRIEVAL_DOCUMENT task types instead.
Vectors are cut to the requested size and L2-normalised here, whatever the API returned.
"""
from __future__ import annotations

import numpy as np

from .llm import get_client

QUERY_FORMAT = "task: search result | query: {}"
PASSAGE_FORMAT = "title: none | text: {}"


def _uses_task_types(model: str) -> bool:
    return model.startswith(("gemini-embedding-001", "text-embedding-"))


class GeminiEmbedder:
    def __init__(self, model: str, dimensions: int = 768, client=None):
        self.name = model
        self.dimensions = dimensions
        self._client = client

    @property
    def key(self) -> str:
        return f"gemini:{self.name}@{self.dimensions}"

    @property
    def client(self):
        return self._client or get_client()

    def _encode(self, texts: list[str], task_type: str, text_format: str) -> np.ndarray:
        """Unit-length float32 vectors, one row per text (numpy, so cloud mode needs no torch)."""
        if not texts:
            return np.empty((0, self.dimensions), dtype=np.float32)
        if _uses_task_types(self.name):
            values = self.client.embed(texts, model=self.name, dimensions=self.dimensions, task_type=task_type)
        else:
            values = self.client.embed([text_format.format(t) for t in texts], model=self.name,
                                       dimensions=self.dimensions)
        vectors = np.asarray(values, dtype=np.float32)[:, : self.dimensions]
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    def encode_passages(self, texts: list[str]):
        return self._encode(texts, "RETRIEVAL_DOCUMENT", PASSAGE_FORMAT)

    def encode_queries(self, texts: list[str]):
        return self._encode(texts, "RETRIEVAL_QUERY", QUERY_FORMAT)
