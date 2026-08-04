"""Embedding backends used for retrieval and groundedness scoring.

Two implementations share a common interface (`embed(texts) -> np.ndarray`):

* ``HFSentenceEmbedder`` - the real local Hugging Face model
  (``sentence-transformers/all-MiniLM-L6-v2`` by default), loaded through
  the ``sentence-transformers`` library. This is what the assignment asks
  for and is what should be used whenever the model weights are available
  locally (after one-time download).

* ``TfidfOfflineEmbedder`` - a dependency-light, deterministic fallback
  built on scikit-learn's TF-IDF vectorizer. It is used automatically only
  when the Hugging Face model cannot be loaded (e.g. no network access to
  huggingface.co, as is the case inside this development sandbox) so the
  graph can still be exercised end-to-end. It is NOT a Hugging Face model
  and is clearly logged as a fallback whenever it is used. See README.md
  "Known limitations" for details.
"""
from __future__ import annotations

import logging
from typing import List, Protocol

import numpy as np

from .. import config

logger = logging.getLogger("orbitdesk_agent.embedder")


class Embedder(Protocol):
    name: str

    def embed(self, texts: List[str]) -> np.ndarray: ...


class HFSentenceEmbedder:
    """Real local embedding model loaded via sentence-transformers."""

    def __init__(
        self,
        model_name: str = config.EMBEDDING_MODEL_NAME,
        revision: str = config.EMBEDDING_MODEL_REVISION,
    ):
        import time

        from sentence_transformers import SentenceTransformer

        t0 = time.time()
        self._model = SentenceTransformer(model_name, revision=revision)
        self.load_seconds = time.time() - t0
        self.name = f"{model_name}@{revision} (sentence-transformers)"
        logger.info("Loaded HF embedding model %s in %.2fs", self.name, self.load_seconds)

    def embed(self, texts: List[str]) -> np.ndarray:
        vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


class TfidfOfflineEmbedder:
    """Deterministic, no-download fallback embedder (TF-IDF + SVD)."""

    def __init__(self, corpus: List[str] | None = None):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(
            lowercase=True, stop_words="english", ngram_range=(1, 2), max_features=4096
        )
        self._fitted = False
        self.load_seconds = 0.0
        self.name = "tfidf-offline-stub (NOT a Hugging Face model)"
        if corpus:
            self._vectorizer.fit(corpus)
            self._fitted = True

    def fit(self, corpus: List[str]) -> None:
        self._vectorizer.fit(corpus)
        self._fitted = True

    def embed(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            self._vectorizer.fit(texts)
            self._fitted = True
        matrix = self._vectorizer.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms


def build_embedder(corpus_for_stub_fit: List[str] | None = None) -> Embedder:
    """Try to load the real HF embedding model; fall back to the offline stub.

    Returns a tuple-free embedder object; check ``embedder.name`` to see
    which backend is actually active (this is also logged and surfaced in
    CLI / sample-run output).
    """
    if not config.FORCE_OFFLINE_STUB:
        try:
            return HFSentenceEmbedder()
        except Exception as exc:  # noqa: BLE001 - broad on purpose, network/env dependent
            logger.warning(
                "Could not load local HF embedding model (%s). "
                "Falling back to offline TF-IDF stub. Reason: %s",
                config.EMBEDDING_MODEL_NAME,
                exc,
            )
    return TfidfOfflineEmbedder(corpus=corpus_for_stub_fit)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between one vector `a` (1D) and many vectors `b` (2D)."""
    a_norm = a / (np.linalg.norm(a) + 1e-8)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return b_norm @ a_norm
