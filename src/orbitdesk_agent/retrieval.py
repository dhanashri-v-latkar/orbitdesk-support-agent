"""Builds a searchable embedding index over KB chunks + resolved cases."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

import numpy as np

from . import config
from .kb import Chunk, load_all_chunks
from .models.embedder import Embedder, build_embedder, cosine_similarity

logger = logging.getLogger("orbitdesk_agent.retrieval")


@dataclass
class RetrievedEvidence:
    chunk: Chunk
    score: float

    def as_source_dict(self) -> dict:
        return self.chunk.as_source_dict()


class RetrievalIndex:
    def __init__(self, embedder: Embedder | None = None):
        self.chunks: List[Chunk] = load_all_chunks()
        texts = [c.text for c in self.chunks]
        self.embedder = embedder or build_embedder(corpus_for_stub_fit=texts)
        self._matrix = self.embedder.embed(texts)
        logger.info(
            "Retrieval index ready: %d chunks embedded with %s",
            len(self.chunks),
            self.embedder.name,
        )

    def search(self, query: str, top_k: int = config.RETRIEVAL_TOP_K) -> List[RetrievedEvidence]:
        q_vec = self.embedder.embed([query])[0]
        sims = cosine_similarity(q_vec, self._matrix)
        order = np.argsort(-sims)[:top_k]
        return [RetrievedEvidence(chunk=self.chunks[i], score=float(sims[i])) for i in order]

    def max_similarity(self, query: str) -> float:
        results = self.search(query, top_k=1)
        return results[0].score if results else 0.0
